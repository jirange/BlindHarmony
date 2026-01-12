import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import pickle
from tqdm import tqdm

# -------------------------- 配置你的文件路径 --------------------------
root_dir = "/home/lengjingcheng/ADNI/"  # 你的T1文件路径
save_dir = "./data/ADNI/144-176/"  # 预处理后数据保存目录
target_spacing = (1.2, 1.2, 1.2)  # 论文要求的分辨率
# ---------------------------------------------------------------------
import glob
# 1. 批量查找ADNI的DICOM序列（匹配你的路径格式）
def find_adni_dicom_series(root_dir):
    """
    查找ADNI的DICOM序列（按患者/序列分组，避免单文件加载）
    返回：每个序列的目录列表（每个目录对应一个3D MRI体积的所有DICOM文件）
    """
    series_dirs = []
    # 匹配路径：ADNI/[患者ID]/MP-RAGE/[日期]/[序列ID]/
    pattern = os.path.join(root_dir, "*", "MP-RAGE", "*", "*")
    for dir_path in glob.glob(pattern):
        # 检查目录下是否有.dcm文件
        dicom_files = glob.glob(os.path.join(dir_path, "*.dcm"))
        if len(dicom_files) > 0:
            series_dirs.append(dir_path)
            print(f"找到DICOM序列：{dir_path}")
    return series_dirs

# 查找所有ADNI DICOM序列
dicom_series_dirs = find_adni_dicom_series(root_dir)
print(f"\n共找到{len(dicom_series_dirs)}个ADNI MP-RAGE序列")


# 1. 创建保存目录
os.makedirs(save_dir, exist_ok=True)

# 3. 加载DICOM序列为3D体积（核心改动：替换nii加载为dicom加载）
def load_dicom_series_to_3d(series_dir, target_spacing):
    """
    输入：DICOM序列目录、目标分辨率
    输出：重采样后的3D numpy数组（Z,H,W），Z为切片数
    """
    # 步骤1：读取DICOM序列为3D图像
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(series_dir)
    reader.SetFileNames(dicom_files)
    img = reader.Execute()  # 3D SITK图像
    
    # 步骤2：重采样（复用原逻辑，匹配论文1.2×1.2×1.2分辨率）
    original_spacing = img.GetSpacing()
    original_size = img.GetSize()
    
    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_spacing[0])),
        int(round(original_size[1] * original_spacing[1] / target_spacing[1])),
        int(round(original_size[2] * original_spacing[2] / target_spacing[2]))
    ]
    
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkBSpline)  # 保持解剖结构
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    
    resampled_img = resampler.Execute(img)
    return sitk.GetArrayFromImage(resampled_img)  # shape: (Z, H, W)


# 3. min-max归一化（论文要求，每个切片单独归一化）
def min_max_normalize(slice_arr):
    """输入：单张切片数组（H,W），输出：归一化到[0,1]的数组"""
    min_val = np.min(slice_arr)
    max_val = np.max(slice_arr)
    if max_val - min_val < 1e-6:  # 纯背景切片
        return np.zeros_like(slice_arr, dtype=np.float32)
    return ((slice_arr - min_val) / (max_val - min_val)).astype(np.float32)

# 保存pickle（协议4，匹配原代码）
def save_pkl(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=4)
import cv2
def resize_to_144x176(slice_arr):
    """将任意尺寸切片转为144×176，保持比例+裁剪"""
    target_h, target_w = 144, 176
    h, w = slice_arr.shape
    
    # 第一步：按比例缩放（保证长边匹配目标尺寸）
    scale = max(target_h/h, target_w/w)
    new_h, new_w = int(h*scale), int(w*scale)
    resized = cv2.resize(slice_arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # 第二步：中心裁剪到目标尺寸
    start_h = (new_h - target_h) // 2
    start_w = (new_w - target_w) // 2
    cropped = resized[start_h:start_h+target_h, start_w:start_w+target_w]
    
    return cropped.astype(np.float32)

def process_all():
    # 4. 批量加载并预处理所有文件
    all_target_slices = []  # 汇总所有目标域训练切片
    all_source_slices = []  # 汇总所有源域测试切片

    for series_dir in dicom_series_dirs:
        print(f"\n处理序列：{series_dir}")
        # 加载DICOM序列并完成重采样
        resampled_3d = load_dicom_series_to_3d(series_dir, target_spacing)
        print(f"  重采样后3D体积形状：{resampled_3d.shape} (Z,H,W)")

        # 拆分切片+过滤背景+归一化+缩放
        valid_slices = []
        for z in tqdm(range(resampled_3d.shape[0]), desc=f"  处理切片"):
            slice_2d = resampled_3d[z, :, :]
            # 过滤纯背景切片
            if np.sum(slice_2d) > 0:
                # 归一化→缩放→扩展维度（适配ADNI.py的(144,176,1)格式）
                normalized_slice = min_max_normalize(slice_2d)
                # print(normalized_slice.shape)
                resized_slice = resize_to_144x176(normalized_slice)  # 转为144×176
                expanded_slice = np.expand_dims(resized_slice, axis=-1)  # 扩展为(144,176,1)
                valid_slices.append(expanded_slice)

        print(f"  有效切片数：{len(valid_slices)}")

        # 按8:2拆分当前序列的切片到目标域/源域
        split_idx = int(len(valid_slices) * 0.8)
        all_target_slices.extend(valid_slices[:split_idx])
        all_source_slices.extend(valid_slices[split_idx:])

    # 保存为论文兼容的pickle文件（可直接被ADNI.py加载）
    # 若用于训练流模型，可改为论文ADNI的命名：folder35177_train.pklv4
    save_pkl(all_target_slices, os.path.join(save_dir, "target_train.pklv4"))
    save_pkl(all_source_slices, os.path.join(save_dir, "source_test.pklv4"))

    # 额外保存为论文ADNI训练/验证/测试格式（7:1:2拆分）
    total_slices = all_target_slices + all_source_slices
    split1 = int(len(total_slices) * 0.7)
    split2 = int(len(total_slices) * 0.8)
    train_slices = total_slices[:split1]
    val_slices = total_slices[split1:split2]
    test_slices = total_slices[split2:]
    
    save_pkl(train_slices, os.path.join(save_dir, "folder35177_train.pklv4"))
    save_pkl(val_slices, os.path.join(save_dir, "folder35177_val.pklv4"))
    save_pkl(test_slices, os.path.join(save_dir, "folder35177_test.pklv4"))

    print(f"\nADNI数据预处理完成！")
    print(f"保存路径：{save_dir}")
    print(f"- 目标域训练切片：{len(all_target_slices)} 张")
    print(f"- 源域测试切片：{len(all_source_slices)} 张")
    print(f"- 论文格式训练切片：{len(train_slices)} 张")
    print(f"- 论文格式验证切片：{len(val_slices)} 张")
    print(f"- 论文格式测试切片：{len(test_slices)} 张")


process_all()


