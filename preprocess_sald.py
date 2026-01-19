import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import pickle
from tqdm import tqdm
import glob
import cv2

# -------------------------- 配置你的文件路径 --------------------------
root_dir = "/nas/ljc/SALD/sub-031274_sub-031767/"  # 你的T1文件路径
save_dir = "./data/SALD/144-176/all493/"  # 预处理后数据保存目录
target_spacing = (1.2, 1.2, 1.2)  # 论文要求的分辨率
target_subjects = -1  # 匹配论文100名受试者规模
target_total_slices = 10000  # 新增：匹配论文10k总切片数
# ---------------------------------------------------------------------

# 1. 批量查找所有受试者的T1w.nii.gz文件，并去重（按受试者ID分组）
def get_subject_nii_paths(root_dir):
    """
    提取所有受试者的T1文件，按受试者ID去重，返回前100名的文件路径
    """
    # 匹配路径：sub-*/anat/sub-*_T1w.nii.gz → 提取受试者ID（sub-xxxxxx）
    nii_paths = glob.glob(os.path.join(root_dir, "sub-*/anat/sub-*_T1w.nii.gz"), recursive=True)
    
    # 按受试者ID去重（避免同一受试者多个文件）
    subject_files = {}
    for path in nii_paths:
        # 提取受试者ID：从路径中截取"sub-xxxxxx"部分
        subject_id = os.path.basename(os.path.dirname(os.path.dirname(path)))  # 取sub-xxxxxx目录名
        if subject_id not in subject_files:
            subject_files[subject_id] = path  # 每个受试者只保留1个T1文件
    
    # 筛选前100名受试者的文件
    subject_ids = list(subject_files.keys())[:target_subjects]
    selected_nii_paths = [subject_files[sid] for sid in subject_ids]
    
    print(f"筛选出{len(selected_nii_paths)}名受试者的T1文件（目标100名）：")
    for i, (sid, path) in enumerate(zip(subject_ids, selected_nii_paths)):
        print(f"{i+1}. {sid} → {path}")
    
    return selected_nii_paths, subject_ids

# 获取100名受试者的文件路径
nii_paths, subject_ids = get_subject_nii_paths(root_dir)

# 1. 创建保存目录
os.makedirs(save_dir, exist_ok=True)

# 2. 重采样函数（匹配论文分辨率）
def resample_nii(nii_path, target_spacing):
    """
    输入：NIfTI文件路径、目标分辨率
    输出：重采样后的3D numpy数组（Z,H,W），Z为切片数
    """
    img = sitk.ReadImage(nii_path)
    original_spacing = img.GetSpacing()
    original_size = img.GetSize()
    
    # 计算新尺寸
    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_spacing[0])),
        int(round(original_size[1] * original_spacing[1] / target_spacing[1])),
        int(round(original_size[2] * original_spacing[2] / target_spacing[2]))
    ]
    
    # 重采样（保持解剖结构）
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkBSpline)
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    
    resampled_img = resampler.Execute(img)
    return sitk.GetArrayFromImage(resampled_img)  # shape: (Z, H, W)

# 3. min-max归一化（论文要求，每个切片单独归一化）
def min_max_normalize(slice_arr):
    min_val = np.min(slice_arr)
    max_val = np.max(slice_arr)
    # 1. 过滤纯背景切片（信号和为0）
    if np.sum(slice_arr) < 1e-6:
        return np.zeros_like(slice_arr, dtype=np.float32)
    # 2. 过滤除零情况（max-min接近0）
    if np.isclose(max_val, min_val, atol=1e-6):
        return np.zeros_like(slice_arr, dtype=np.float32)
    # 3. 计算归一化，并用np.clip防止NaN/Inf
    normalized = (slice_arr - min_val) / (max_val - min_val)
    normalized = np.clip(normalized, 0.0, 1.0)  # 限制在[0,1]
    # 4. 替换NaN/Inf为0
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    return normalized.astype(np.float32)

# 保存pickle（协议4，匹配原代码）
def save_pkl(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=4)

# 4. 缩放函数（修正维度+值范围）
def resize_to_144x176(slice_arr, subj_id=None, slice_idx=None):
    """将任意尺寸切片转为144×176，保持比例+裁剪，确保值范围在[0,1]"""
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
    
    # ===================== 新增：异常值检测+提醒 =====================
    # 1. 检测NaN/Inf
    has_nan = np.isnan(cropped).any()
    has_inf = np.isinf(cropped).any()
    # 2. 检测超出[0,1]范围的值
    below_0 = np.sum(cropped < 0.0)
    above_1 = np.sum(cropped > 1.0)
    # 3. 有异常则打印告警
    if has_nan or has_inf or below_0 > 0 or above_1 > 0:
        # 构建告警信息（定位到具体受试者+切片）
        pos_info = f"受试者{subj_id}的第{slice_idx}张切片" if (subj_id and slice_idx) else "未知切片"
        warn_msg = f"\n⚠️ 异常值告警 → {pos_info}："
        if has_nan:
            warn_msg += f"\n  - 包含NaN值（数量：{np.sum(np.isnan(cropped))}）"
        if has_inf:
            warn_msg += f"\n  - 包含Inf值（数量：{np.sum(np.isinf(cropped))}）"
        if below_0 > 0:
            warn_msg += f"\n  - 低于0的值：{below_0}个（最小值：{np.min(cropped):.6f}）"
        if above_1 > 0:
            warn_msg += f"\n  - 高于1的值：{above_1}个（最大值：{np.max(cropped):.6f}）"
        print(warn_msg)
    # =================================================================
    

    # 新增：再次校验值范围（避免缩放引入异常值）
    cropped = np.clip(cropped, 0.0, 1.0)
    cropped = np.nan_to_num(cropped, nan=0.0, posinf=1.0, neginf=0.0)
    
    return cropped.astype(np.float32)

# 5. 单文件处理函数（备用）
def process_one():
    # 仅用于单文件测试，需先定义nii_path
    if len(nii_paths) == 0:
        print("无可用的NIfTI文件！")
        return
    nii_path = nii_paths[0]
    # 4. 加载并预处理数据
    resampled_3d = resample_nii(nii_path, target_spacing)
    print(f"重采样后数据形状：{resampled_3d.shape} (Z,H,W)")

    # 5. 拆分切片+过滤背景+归一化
    valid_slices = []  # 存储有效切片（非纯背景）
    for z in tqdm(range(resampled_3d.shape[0]), desc="处理切片"):
        slice_2d = resampled_3d[z, :, :]
        # 过滤纯背景切片（信号值之和>0）
        if np.sum(slice_2d) > 0:
            normalized_slice = min_max_normalize(slice_2d)
            valid_slices.append(normalized_slice)

    print(f"有效切片数：{len(valid_slices)}")

    # 6. 保存为pickle格式（和原代码加载逻辑一致）
    # 分目标域训练集、源域测试集（若只有1个样本，可按8:2拆分）
    split_idx = int(len(valid_slices) * 0.8)
    target_train_slices = valid_slices[:split_idx]  # 目标域训练数据（用于生成ref）
    source_test_slices = valid_slices[split_idx:]   # 源域测试数据（待协调）

    save_pkl(target_train_slices, os.path.join(save_dir, "target_train.pklv4"))
    save_pkl(source_test_slices, os.path.join(save_dir, "source_test.pklv4"))

    print(f"预处理完成！文件保存至：{save_dir}")
    print(f"- 目标域训练切片：{len(target_train_slices)} 张")
    print(f"- 源域测试切片：{len(source_test_slices)} 张")

# 6. 全量切片处理函数（备用）
def process_all():
    all_slices = []  # 汇总所有有效切片
    
    for nii_path in tqdm(nii_paths):
        print(f"\n处理文件：{nii_path}")
        resampled_3d = resample_nii(nii_path, target_spacing)
        print(f"  重采样后数据形状：{resampled_3d.shape} (Z,H,W)")

        # 拆分切片+过滤背景+归一化+缩放
        valid_slices = []
        for z in tqdm(range(resampled_3d.shape[0]), desc=f"  处理{os.path.basename(nii_path)}切片"):
            slice_2d = resampled_3d[z, :, :]
            if np.sum(slice_2d) > 0:  # 过滤纯背景
                normalized_slice = min_max_normalize(slice_2d)
                resized_slice = resize_to_144x176(normalized_slice)  # 缩放为144×176
                # 修正维度：从(144,176) → (1,144,176)（通道在前）
                expanded_slice = np.expand_dims(resized_slice, axis=0)  # 关键修正！
                all_slices.append(expanded_slice)
        
        # # 提前终止：达到目标切片数10k时停止加载
        # if len(all_slices) >= target_total_slices:
        #     all_slices = all_slices[:target_total_slices]  # 截断到10k
        #     print(f"\n已收集{target_total_slices}张切片，停止加载")
        #     break

    print(f"\n总有效切片数：{len(all_slices)}")
    
    # 按论文拆分比例：7:1:2（训练:验证:测试），匹配ADNI训练代码命名
    split1 = int(len(all_slices) * 0.7)  # 70%训练集（7k）
    split2 = int(len(all_slices) * 0.8)  # 10%验证集（1k）
    train_slices = all_slices[:split1]
    val_slices = all_slices[split1:split2]
    test_slices = all_slices[split2:]
    
    # 保存为论文ADNI训练代码兼容的文件名
    save_pkl(train_slices, os.path.join(save_dir, "folder35177_train.pklv4"))
    save_pkl(val_slices, os.path.join(save_dir, "folder35177_val.pklv4"))
    save_pkl(test_slices, os.path.join(save_dir, "folder35177_test.pklv4"))
    
    # 同时保存SALD命名的文件（备用）
    save_pkl(train_slices, os.path.join(save_dir, "target_train.pklv4"))
    save_pkl(test_slices, os.path.join(save_dir, "source_test.pklv4"))

    print(f"\nSALD数据预处理完成！文件保存至：{save_dir}")
    print(f"- 训练切片（70%）：{len(train_slices)} 张（匹配论文7k规模）")
    print(f"- 验证切片（10%）：{len(val_slices)} 张")
    print(f"- 测试切片（20%）：{len(test_slices)} 张（匹配论文2k规模）")

# 7. 按100名受试者批量处理（7:1:2拆分受试者）→ 核心函数
def process_by_subjects():
    # 按7:1:2拆分100名受试者：70训练/10验证/20测试
    all_num = len(subject_ids)
    train_subj_num = int(all_num * 0.7)  # 70名
    val_subj_num = int(all_num * 0.1)    # 10名
    test_subj_num = all_num - train_subj_num - val_subj_num  # 20名
    
    print("预计数量： ",train_subj_num,val_subj_num,test_subj_num)
    train_subj_ids = subject_ids[:train_subj_num]
    val_subj_ids = subject_ids[train_subj_num:train_subj_num+val_subj_num]
    test_subj_ids = subject_ids[train_subj_num+val_subj_num:]
    
    # 初始化各集切片列表
    train_slices = []
    val_slices = []
    test_slices = []
    
    # 单受试者最大有效切片数（匹配论文：10k/100=100张/人）
    max_slices_per_subject = 150
    # 信号阈值过滤（过滤低质量切片，保留核心脑部区域）
    signal_threshold = 0.1  # 切片中>0的像素占比≥5%才保留
    
    # 遍历所有100名受试者的文件
    for idx, (nii_path, subj_id) in enumerate(zip(nii_paths, subject_ids)):
        print(f"\n处理第{idx+1}/{len(nii_paths)}名受试者：{subj_id}")
        resampled_3d = resample_nii(nii_path, target_spacing)
        print(f"  重采样后数据形状：{resampled_3d.shape} (Z,H,W)")

        # 拆分切片+过滤背景+归一化+缩放
        valid_slices = []
        for z in tqdm(range(resampled_3d.shape[0]), desc=f"  处理{subj_id}切片"):
            slice_2d = resampled_3d[z, :, :]
            
            # 1. 过滤纯背景切片（sum>0）
            if np.sum(slice_2d) < 1e-6:
                continue
            
            # 2. 过滤低信号切片（有效像素占比≥5%）
            non_zero_pixels = np.count_nonzero(slice_2d)
            total_pixels = slice_2d.shape[0] * slice_2d.shape[1]
            if non_zero_pixels / total_pixels < signal_threshold:
                continue
            
            # 3. 归一化+缩放
            normalized_slice = min_max_normalize(slice_2d)
            resized_slice = resize_to_144x176(normalized_slice,subj_id=subj_id,slice_idx=z)
            expanded_slice = np.expand_dims(resized_slice, axis=-1)  # (144,176,1)
            valid_slices.append(expanded_slice)
        
        # 限制单受试者切片数（最多100张）
        if len(valid_slices) > max_slices_per_subject:
            # 保留中间切片（核心脑部区域，丢弃边缘低质量切片）
            start_idx = (len(valid_slices) - max_slices_per_subject) // 2
            valid_slices = valid_slices[start_idx:start_idx+max_slices_per_subject]
        print(f"  {subj_id}有效切片数（过滤后）：{len(valid_slices)}")
        
        # 按受试者分组添加到对应集合
        if subj_id in train_subj_ids:
            train_slices.extend(valid_slices)
        elif subj_id in val_subj_ids:
            val_slices.extend(valid_slices)
        else:
            test_slices.extend(valid_slices)
    
    # 打印最终统计（匹配论文规模）
    print(f"\n=== 100名SALD受试者切片统计（过滤后） ===")
    print(f"训练集（70名）：{len(train_slices)} 张切片（预期≈7k）")
    print(f"验证集（10名）：{len(val_slices)} 张切片（预期≈1k）")
    print(f"测试集（20名）：{len(test_slices)} 张切片（预期≈2k）")
    print(f"总计：{len(train_slices)+len(val_slices)+len(test_slices)} 张切片（预期≈10k）")
    
    # 保存文件（匹配BlindHarmony的ADNI加载逻辑）
    save_pkl(train_slices, os.path.join(save_dir, "folder35177_train.pklv4"))
    save_pkl(val_slices, os.path.join(save_dir, "folder35177_val.pklv4"))
    save_pkl(test_slices, os.path.join(save_dir, "folder35177_test.pklv4"))
    save_pkl(train_slices, os.path.join(save_dir, "target_train.pklv4"))
    save_pkl(test_slices, os.path.join(save_dir, "source_test.pklv4"))

    print(f"\nSALD数据预处理完成！文件保存至：{save_dir}")

if __name__ == "__main__":
    process_by_subjects()
    # process_all()
