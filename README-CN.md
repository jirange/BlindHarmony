  Attempting uninstall: torch
    Found existing installation: torch 1.12.1
    Uninstalling torch-1.12.1:
      Successfully uninstalled torch-1.12.1
Successfully installed filelock-3.20.3 jinja2-3.1.6 mpmath-1.3.0 nvidia-cublas-cu12-12.8.4.1 nvidia-cuda-cupti-cu12-12.8.90 nvidia-cuda-nvrtc-cu12-12.8.93 nvidia-cuda-runtime-cu12-12.8.90 nvidia-cudnn-cu12-9.10.2.21 nvidia-cufft-cu12-11.3.3.83 nvidia-cufile-cu12-1.13.1.3 nvidia-curand-cu12-10.3.9.90 nvidia-cusolver-cu12-11.7.3.90 nvidia-cusparse-cu12-12.5.8.93 nvidia-cusparselt-cu12-0.7.1 nvidia-nccl-cu12-2.27.5 nvidia-nvjitlink-cu12-12.8.93 nvidia-nvshmem-cu12-3.3.20 nvidia-nvtx-cu12-12.8.90 sympy-1.14.0 torch-2.9.1 torchaudio-2.9.1 torchvision-0.24.1 triton-3.5.1 typing_extensions-4.15.0

```bash
cd codes/BlindHarmony/
conda activate BlindHarmony
export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

# BlindHarmony  
MR 图像“盲” harmonization 官方实现  
> H. Jeong, H. Byun, D. Kang, J. Lee, _BlindHarmony: 基于 Flow 模型的 MR 图像“盲” Harmonization_, ICCV 2023  
> [[arXiv]](https://arxiv.org/abs/2305.10732)

## 依赖  
流模型训练采用 Neural Spline Flow，仓库地址：https://github.com/bayesiains/nsf.git  

可使用 `environment.yml` 一键安装所需包，或创建完整 Conda 环境：  
```bash
conda env create -f environment.yml
```

## 数据集  
完整的 OASIS-3 数据可在 https://www.oasis-brains.org 获取。

## 预训练模型  
检查点下载链接（Google Drive）：  
https://drive.google.com/drive/folders/1AuCYGiNOZ8hWrqiV_npsjmcodNVfRb6z?usp=share_link

## 使用说明  
运行实验前需设置环境变量 `DATAROOT`。

### 流模型训练  
运行 `train_flow.py`。

### 基于仿真数据的 harmonization  
运行 `BlindHarmony_simulated_data.py`。

### 基于真实数据的 harmonization  
运行 `BlindHarmony_real_data.py`。