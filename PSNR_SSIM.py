import pickle
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')   # 必须放在 import pyplot 之前
import matplotlib.pyplot as plt

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import os

import argparse

parser = argparse.ArgumentParser(description="Compute PSNR/SSIM for harmonized MRIs")
parser.add_argument("--target",  default="./data/SALD/144-176/all493/folder35177_val.pklv4",
                   help="target (ground-truth) pklv4 path")
parser.add_argument("--source",  default="./inf_simul_data/SALD-12bit_batch256folder35177_train_source_raw_log.pklv4",
                   help="source (simulated) pklv4 path")
parser.add_argument("--harmonized", default="./inf_simul_data/SALD-12bit_batch256folder35177_train_harmonized_pro_log_alpha1_0.001_fidel_1000.0_grad_0.001_num_10.pklv4",
                   help="harmonized output pklv4 path")
args = parser.parse_args()

# 用 args.xxx 代替原来的变量
target_pkl_path   = args.target
source_raw_pkl_path = args.source
harmonized_pkl_path = args.harmonized

name = os.path.basename(source_raw_pkl_path).split("_source_raw_")[0]
mode = source_raw_pkl_path.split("_source_raw_")[-1].split(".")[0]
# # -------------------------- 配置文件路径 --------------------------
# # 1. 目标域金标准（SALD预处理后的文件，作为参考）
# target_pkl_path = "./data/SALD/144-176/top100/target_train.pklv4"
# # 2. 源域原始切片（如ADNI的source_test.pklv4）
# source_raw_pkl_path = "./data/ADNI/144-176/top100/source_test.pklv4"
# # 3. 模型输出的harmonized切片（需先保存模型输出为pklv4格式）
# harmonized_pkl_path = "./inf_simul_data/SALD-12bit_batch256_folder35177_val_harmonized_pro_exp_alpha1_0.001_fidel_1000.0_grad_0.001_num_10.pklv4"
# # 结果保存目录
save_dir = "./results/metrics/"
os.makedirs(save_dir, exist_ok=True)

# # -----------------------------------------------------------------


# # -------------------------- 配置文件路径 --------------------------
# # 1. 目标域金标准：SALD验证集原始切片（未施加模拟变换，作为参考）
# #    对应模拟域推理中pckl的原始文件（folder35177_val.pklv4）
# target_pkl_path = "./data/SALD/144-176/all493/folder35177_val.pklv4"

# # 2. 源域原始切片：模拟变换后的SALD验证集切片（需先生成）
# #    注意：模拟域推理代码中没有保存这个文件，需先补充生成！
# source_raw_pkl_path = "./inf_simul_data/SALD-12bit_batch256folder35177_train_source_raw_log.pklv4"
# # source_raw_pkl_path = "./inf_simul_data/checkpoints_folder35177_val_source_raw_exp.pklv4"

# # 3. 模型输出的harmonized切片：模拟域推理生成的最终结果
# #    替换为你实际运行推理后生成的harmonized文件路径（文件名需和推理代码输出一致）
# # harmonized_pkl_path = "./inf_simul_data/SALD-12bit_batch256_folder35177_val_harmonized_pro_exp_alpha1_0.001_fidel_1000.0_grad_0.001_num_10.pklv4"
# harmonized_pkl_path = "./inf_simul_data/SALD-12bit_batch256folder35177_train_harmonized_pro_log_alpha1_0.001_fidel_1000.0_grad_0.001_num_10.pklv4"

# -----------------------------------------------------------------


# 1. 加载.pklv4文件（适配你的预处理格式：list of (1,144,176) array）
def load_pklv4(path):
    """加载pklv4文件，返回归一化后的切片数组（shape: [N, 144, 176]）"""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    # 转换为numpy数组，去除通道维度，确保值范围[0,1]
    slices = []
    for s in data:
        # s.shape = (1,144,176) → 转为(144,176)
        slice_2d = s.squeeze()
        slice_2d = np.clip(slice_2d, 0.0, 1.0)  # 确保无异常值
        slices.append(slice_2d)
    return np.array(slices)  # shape: (N, 144, 176)

# 加载所有数据
target_slices = load_pklv4(target_pkl_path)       # 目标域（金标准）
source_raw_slices = load_pklv4(source_raw_pkl_path) # 源域原始
harmonized_slices = load_pklv4(harmonized_pkl_path) # 模型输出的harmonized

# 2. 对齐切片数量（取最小长度，避免维度不匹配）
min_num = min(len(target_slices), len(source_raw_slices), len(harmonized_slices))
target_slices = target_slices[:min_num]
source_raw_slices = source_raw_slices[:min_num]
harmonized_slices = harmonized_slices[:min_num]
print(f"对齐后有效切片数：{min_num} 张")

# 3. 计算PSNR/SSIM（仅在脑部有效区域计算，排除背景）
def calculate_metrics(gt_slices, pred_slices):
    """
    计算PSNR和SSIM（仅在有效区域：非背景像素）
    :param gt_slices: 目标域金标准 (N, 144, 176)
    :param pred_slices: 待评估切片 (N, 144, 176)
    :return: psnr_list, ssim_list
    """
    psnr_list = []
    ssim_list = []
    
    for gt, pred in zip(gt_slices, pred_slices):
        # 生成有效区域掩码（排除纯背景：像素值>0.01）
        mask = (gt > 0.01).astype(np.float32)
        if np.sum(mask) < 100:  # 跳过几乎全是背景的切片
            continue
        
        # 计算PSNR（数据范围[0,1]，需指定data_range）
        psnr_val = psnr(gt, pred, data_range=1.0)
        # 计算SSIM（仅在掩码区域，win_size=3适配医学图像）
        ssim_val = ssim(
            gt, pred, 
            data_range=1.0,
            win_size=3,
            full=False,
            mask=mask
        )
        
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
    
    return np.array(psnr_list), np.array(ssim_list)

# 计算源域原始 vs 目标域的指标
source_psnr, source_ssim = calculate_metrics(target_slices, source_raw_slices)
# 计算harmonized后 vs 目标域的指标
harmonized_psnr, harmonized_ssim = calculate_metrics(target_slices, harmonized_slices)

# 4. 统计结果（均值±标准差）
def print_metrics_stats(name, psnr_arr, ssim_arr):
    print(f"\n=== {name} 指标统计 ===")
    print(f"PSNR：{np.mean(psnr_arr):.2f} ± {np.std(psnr_arr):.2f} dB")
    print(f"SSIM：{np.mean(ssim_arr):.4f} ± {np.std(ssim_arr):.4f}")
    print(f"有效计算切片数：{len(psnr_arr)} 张")

# 打印对比结果
print_metrics_stats("源域原始 vs 目标域", source_psnr, source_ssim)
print_metrics_stats("Harmonized后 vs 目标域", harmonized_psnr, harmonized_ssim)

# 计算提升幅度
psnr_improve = np.mean(harmonized_psnr) - np.mean(source_psnr)
ssim_improve = np.mean(harmonized_ssim) - np.mean(source_ssim)
print(f"\n=== 提升幅度 ===")
print(f"PSNR提升：{psnr_improve:.2f} dB")
print(f"SSIM提升：{ssim_improve:.4f}")

# 5. 可视化指标分布（对比源域和harmonized后）
plt.rcParams['font.size'] = 12
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# PSNR分布直方图
ax1.hist(source_psnr, bins=20, alpha=0.5, label="Original", color="red")
ax1.hist(harmonized_psnr, bins=20, alpha=0.5, label="Harmonized", color="blue")
ax1.axvline(np.mean(source_psnr), color="red", linestyle="--", label="Original mean")
ax1.axvline(np.mean(harmonized_psnr), color="blue", linestyle="--", label="Harmonized mean")
ax1.set_xlabel("PSNR (dB)")
ax1.set_ylabel("# Slices")
ax1.set_title("PSNR Distribution")
ax1.legend()
ax1.grid(alpha=0.3)


# SSIM分布直方图
ax2.hist(source_ssim, bins=20, alpha=0.5, label="Original", color="red")
ax2.hist(harmonized_ssim, bins=20, alpha=0.5, label="Harmonized", color="blue")
ax2.axvline(np.mean(source_ssim), color="red", linestyle="--", label="Original mean")
ax2.axvline(np.mean(harmonized_ssim), color="blue", linestyle="--", label="Harmonized mean")
ax2.set_xlabel("SSIM")
ax2.set_ylabel("# Slices")
ax2.set_title("SSIM Distribution")
ax2.legend()
ax2.grid(alpha=0.3)


plt.tight_layout()
plt.savefig(os.path.join(save_dir, "psnr_ssim_distribution.png"), dpi=300, bbox_inches="tight")
plt.close()
print(f"\n指标分布图已保存至： {os.path.join(save_dir, 'psnr_ssim_distribution.png')}")
csv_file = os.path.join(save_dir, "metrics_history.csv")

# 1. 构造一条记录（一行）
row = {
    "name":             name,
    "mode":             mode,
    "psnr_improvement": psnr_improve,
    "ssim_improvement": ssim_improve,

    "num_slices":       len(source_psnr),
    "mean_source_psnr": np.mean(source_psnr),
    "mean_source_ssim": np.mean(source_ssim),
    "mean_harmonized_psnr": np.mean(harmonized_psnr),
    "mean_harmonized_ssim": np.mean(harmonized_ssim),
    "target_pkl":       target_pkl_path,
    "source_raw_pkl":   source_raw_pkl_path,
    "":   harmonized_pkl_path,
}

# 2. 首次运行写表头，后续追加
first_run = not os.path.exists(csv_file)
pd.DataFrame([row]).to_csv(csv_file,
                           mode='a',
                           header=first_run,
                           index=False)

print(f"指标已追加至 {csv_file}")

# # 6. 保存详细指标结果（便于后续分析）
# metrics_results = {
#     "source_psnr": source_psnr.tolist(),
#     "source_ssim": source_ssim.tolist(),
#     "harmonized_psnr": harmonized_psnr.tolist(),
#     "harmonized_ssim": harmonized_ssim.tolist(),
#     "mean_source_psnr": float(np.mean(source_psnr)),
#     "mean_source_ssim": float(np.mean(source_ssim)),
#     "mean_harmonized_psnr": float(np.mean(harmonized_psnr)),
#     "mean_harmonized_ssim": float(np.mean(harmonized_ssim)),
#     "psnr_improvement": float(psnr_improve),
#     "ssim_improvement": float(ssim_improve)
# }

# with open(os.path.join(save_dir, "metrics_results.pkl"), 'wb') as f:
#     pickle.dump(metrics_results, f, protocol=4)
# print(f"详细指标结果已保存至： {os.path.join(save_dir, 'metrics_results.pkl')}")
