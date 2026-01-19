import os
import numpy as np
import scipy.misc
import sacred
import torch
from tqdm import tqdm
import sys
import natsort, glob, pickle, torch
import numpy as np
import os
import torch.distributions
import scipy
from skimage.metrics import peak_signal_noise_ratio as psnr
from tqdm import tqdm
import cv2
# 第三方归一化流库，用于构建论文中的 Neural Spline Flow（NSF）模型
import nde.flows, nde.transforms

import json
# 自定义函数，根据论文设定的网络结构（4 层网络、28 个耦合变换步骤等）初始化流模型，加载预训练权重（flow_best.pt）
from flow_model import  create_flow

# 将配置文件（config.json）中的字典参数转为类属性，对应论文中的超参数设置：    
class Dict2Class(object):
      
    def __init__(self, my_dict):
          
        for key in my_dict:
            setattr(self, key, my_dict[key])
            
def pickleRead(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# 图像格式转换（numpy 数组↔PyTorch 张量），处理通道维度（MRI 为单通道，代码中c=1），适配 GPU 计算
def t(array): return torch.Tensor(np.expand_dims(array.transpose([2, 0, 1]), axis=1).astype(np.float32)).cuda()
def rgb(t): return ((t[:,0,:,:] if len(t.shape) == 4 else t).detach().cpu().numpy().transpose([1, 2, 0]))
def find_files(wildcard): return natsort.natsorted(glob.glob(wildcard, recursive=True))

# 加载论文使用的 OASIS3 数据集（以 pickle 格式存储
# ，生成批量源域图像（img_sc）和目标域参考图像（gt）。
def load_pkls( path,nmax = -1,nmin = 0):
    assert os.path.isfile(path), path
    images = []
    with open(path, "rb") as f:
        images += pickle.load(f)
    assert len(images) > 0, path
    if nmin > 0 or nmax > 0:
        images = images[nmin:nmax]
    else:
        images = images[:]
    return images

# 计算图像梯度（dx/dy），用于生成论文 Eq.2 中的 “非边缘区域掩码 M”（M 是通过阈值筛选源域图像梯度得到的掩码，保留非边缘区域）。
def sobel(image):
    dx = cv2.Sobel(image,cv2.CV_64F,1,0,3)
    dy = cv2.Sobel(image,cv2.CV_64F,0,1,3)
    lr = np.expand_dims(cv2.magnitude(dx,dy),2)
    return lr, np.abs(dx), np.abs(dy)


# 去量化操作，对应论文中 “切片级 min-max 归一化” 预处理（4.1 节），将图像像素值映射到 [0,1] 范围，适配流模型的输入要求
# Preprocessing
def dequant(img, num_bits=12):
    """
    input: image with either int8 or float (range [0,1]) pixel values
    output: uniformly dequantized image with float (range [0,2**num_bits-1]) pixel values
    """
    
    
    if img.dtype == torch.uint8:
        img = img.float() # Already in [0,255]
    else:
        img = img * 255. # [0,1] -> [0,255]

    if num_bits != 8:
        img = torch.floor(img / 2 ** (8 - num_bits)) # [0, 255] -> [0, num_bins - 1]

    # Uniform dequantization.
    img = img + torch.rand_like(img)

    return img
# 去量化逆操作：将流模型输出的去量化图像转回 [0,1] 范围，方便后续保存 / 计算 PSNR；
def dequant_inverse(inputs, num_bits=12):
    """
    input: uniformly dequantized image with float (range [0,2**num_bits-1]) pixel values
    output: image with float (range [0,1]) pixel values
    """
    # Discretize the pixel values.
    
    inputs = torch.floor(inputs)
    # Convert to a float in [0, 1].
    inputs = inputs * (256 / 2**num_bits) / 255
    inputs = torch.clamp(inputs, 0, 1)
    return inputs

# 论文中对每个 MRI 切片单独做 min-max 归一化，消除不同切片的强度范围差异
def min_max(img):
    """
    input: image with float32 pixel values
    output: min-max normalized image with float32 (range [0,1]) pixel values
    """
    img_min, img_max = img.min(), img.max()
    # img_min = 0
    img_normalized = ((img - img_min)/(img_max - img_min)).astype('float32')
    #img_normalized = dequant(torch.from_numpy(img_normalized))
    return torch.from_numpy(img_normalized)

def BlindHarmony(img,model,alpha,beta_fidel,beta_grad,num,init,th=30):
    with torch.no_grad():
        # 步骤1：生成非边缘区域掩码（论文Eq.2的M）
        _,dx,dy = sobel(img)
        Gmx = (dx<np.percentile(dx,th,axis=(0,1), keepdims=True))*(img >.05)
        Gmy = (dy<np.percentile(dy,th,axis=(0,1), keepdims=True))*(img >.05)
        #sr_0 = gt15 # float (range [0,2**num_bits-1])
        sr_0 = init
        # 步骤2：初始图像正向变换到潜向量z
        z, logabsdet = model._transform(dequant(t(sr_0)), context=None)

        sr = sr_0 # float (range [0,2**num_bits-1]) # 初始化协调图像
        for temperature in range(0, num):
            #print(temperature)
            # 子步骤1：计算边缘约束梯度（Eq.2）
            dx = Gmx*cv2.Sobel(sr,cv2.CV_64F,1,0,3)
            dy = Gmy*cv2.Sobel(sr,cv2.CV_64F,0,1,3)
            grad_grad= -(cv2.Sobel(np.sign(dx),cv2.CV_64F,1,0,3) + cv2.Sobel(np.sign(dy),cv2.CV_64F,0,1,3))
            
            # 子步骤2：计算相关性约束梯度（Eq.1的NCC）
            grad_fidel = -img/(1e-6+np.sqrt(np.sum(sr**2,(0,1), keepdims=True)))/(1e-6+np.sqrt(np.sum(img**2,(0,1), keepdims=True))) \
                + np.sum(sr*img,(0,1), keepdims=True)*sr/(1e-6+np.sqrt(np.sum(sr**2,(0,1), keepdims=True))**3)/(1e-6+np.sqrt(np.sum(img**2,(0,1), keepdims=True)))
            
            # 子步骤3：总梯度（β1*NCC + β2*边缘约束）
            #imshow(10*beta_fidel*grad_fidel[:,:,0])
            grad = beta_fidel*grad_fidel + beta_grad*grad_grad

            # 子步骤4：图像域更新（梯度下降）
            sr_grad = sr - grad
             # 子步骤5：潜向量域更新（约束z接近高斯中心）
            z, logabsdet = model._transform(dequant(t(sr_grad)), context=None)
            
            z = (1-alpha) * z   # 论文Eq.12的α正则化
            # 子步骤6：逆向变换回图像域
            sr, logabsdet0 = model._transform.inverse(z, context=None)
            sr = rgb(dequant_inverse(sr))

            # 异常值处理：避免NaN/无穷大
            if np.any(np.isnan(sr)) or np.any(np.isinf(sr)) or np.sum(sr) == 0 or np.any((sr>100)): 
                sr = sr_grad 
            
    return sr


def create_all_dirs(path):
    if "." in path.split("/")[-1]:
        dirs = os.path.dirname(path)
    else:
        dirs = path
    os.makedirs(dirs, exist_ok=True)
    
def to_pklv4(obj, path, vebose=False):
    create_all_dirs(path)
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    if vebose:
        print("Wrote {}".format(path))
        
def gen_sc(pckl_sc,ze,batch):
    h, w = pckl_sc[0].shape[:2]
    gt = np.zeros((h, w, batch))
    img_sc = np.zeros((h, w, batch))    
    # img_sc = np.zeros((pckl_sc[0].shape[0],pckl_sc[0].shape[1],batch))
    for i in range(batch):
        tmp = (pckl_sc[i+batch*ze])
        img_sc[:,:,i:i+1] = (tmp-np.min(tmp))/(np.max(tmp)-np.min(tmp))
        
    return img_sc,gt

# ValueError: could not broadcast input array from shape (213,147) into shape (213,147,1)
# ValueError: too many values to unpack (expected 2)
# def gen_sc(pckl_sc, ze, batch):
#     h, w = pckl_sc[0].shape[:2]
#     gt = np.zeros((h, w, batch))
#     img_sc = np.zeros((h, w, batch))
#     for i in range(batch):
#         tmp = pckl_sc[i + batch * ze]
#         tmp = (tmp - np.min(tmp)) / (np.max(tmp) - np.min(tmp))
#         gt[:, :, i:i+1] = tmp[..., np.newaxis]          # 原始归一化
#         img_sc[:, :, i:i+1] = tmp[..., np.newaxis]      # 先复制，再下面可做 gamma/exp
#     # 这里示例不做额外非线性，如需可再改
#     return img_sc, gt

# os.environ["CUDA_VISIBLE_DEVICES"]='0'

#%env DATAROOT="/home/hwihun/Flow_grad/nsf-master/data/"

# 代码原本适配 OASIS3 的 144×176 切片，而你的 SALD 数据重采样后是 213×147
c,h,w = 1,144,176
import pickle
with open("./data/SALD/144-176/target_train.pklv4", 'rb') as f:
    sample_slice = pickle.load(f)[0]  # 取第一张切片
h, w = sample_slice.shape  # 自动适配213,147
c = 1  # MRI单通道不变

# run_dir = '/home/hwihun/blindharmony/nsf/runs/images/ADNI-12bit_batch256'
# todo 检查点路径
# run_dir = '/home/lengjingcheng/codes/BlindHarmony/checkpoints'
run_dir = '/home/lengjingcheng/codes/BlindHarmony/runs/SALD-12bit_batch128_acc2'
flow_checkpoint = run_dir + '/flow_best.pt'
conf_path = run_dir + '/config.json'

with open(conf_path) as f:
    conf_dict = json.load(f)
    config = Dict2Class(conf_dict)

# There are 14486534 trainable parameters in this model.
device = torch.device('cuda')
torch.set_default_tensor_type('torch.cuda.FloatTensor')
model = create_flow(c, h, w,flow_checkpoint, config).to(device)
model.eval()

# 目标域训练数据（OASIS3 的 Siemens TrioTim 扫描仪图像），用于计算初始图像ref（训练数据平均）
# 生成初始图像（目标域平均图像）
# 计算目标域训练数据的平均图像（ref），作为BlindHarmony函数的初始值（论文 3.3 节的 x0）；
# 加载 1000 张目标域切片，归一化后求平均，最终得到 [144,176,50] 的平均图像。
# pckl_tr = load_pkls('/fast_storage/hwihun/pkls/folder35177_resample_train.pklv4',1000,0)
# 加载我的目标域数据
# pckl_tr = load_pkls('./data/SALD/144-176/target_train.pklv4',1000,0)
pckl_tr = load_pkls('./data/SALD/144-176/top100/folder35177_train.pklv4',1000,0)

# ref = np.zeros([144, 176, 50])
# 改为：基于自动获取的h/w创建ref
ref = np.zeros([h, w, 50])  # 现在是(213,147,50)，匹配你的切片尺寸
for i in range(0,1000):
    # 原代码
    # slice = pckl_tr[i]
    # ref[:,:,i%50:i%50+1] += (slice-np.min(slice))/(np.max(slice)-np.min(slice))/20

    # 改为（添加reshape确保是2D）
    slice = pckl_tr[i].reshape(h, w)  # 强制匹配h/w，避免维度异常
    norm_slice = (slice - np.min(slice)) / (np.max(slice) - np.min(slice) + 1e-8)  # 加小值防除0
    ref[:, :, i%50:i%50+1] += norm_slice[:, :, np.newaxis] / 20  # 扩展维度为(h,w,1)，匹配ref的最后一维

# NameError: name 'batch' is not defined
batch = 50          # 每批同时处理 50 张

num = 10
alpha = 1e-3
beta_fidel = 1e3
beta_grad = 1e-3
init_val = 'mean'

name = 'SALD-12bit_batch128_acc2-SALDtest'
# 源域测试数据（4 个真实源域图像，对应论文 4.4 节 “Real-world data application”）
# pckl_sc = load_pkls(f'/fast_storage/hwihun/pkls_BH/folder{name}_test_paired_source.pklv4')
pckl_sc = load_pkls("./data/SALD/144-176/top100/source_test.pklv4")  # 加载我的源域数据
# pckl_sc = load_pkls("./data/ADNI/144-176/source_test.pklv4")  # 加载我的源域数据
imgs_har = []
for ze in tqdm(range(int(len(pckl_sc)/batch))):
    img_sc,gt = gen_sc(pckl_sc,ze,batch)
    init = ref
    img_BlindHarmony = BlindHarmony(img_sc,model,alpha,beta_fidel,beta_grad,num,init)
    for i in range(batch):
        imgs_har.append(img_BlindHarmony[:,:,i])

to_pklv4(imgs_har, f'./inf_real_data/harmonized_pro_{name}_alpha_{alpha}_fidel_{beta_fidel}_grad_{beta_grad}_num_{num}.pklv4', vebose=True)