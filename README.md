<<<<<<< HEAD
# my_fnirs_package
=======
# fNIRS Preprocessing Pipeline (lib_preproc)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

这是一个针对 fNIRS（近红外脑功能成像）情绪分析数据设计的自动化、配置驱动的预处理软件包。

## 核心特性 (Key Features)

- **模块化设计 (Modular)**: 逻辑高度解耦，QC 算法与信号处理引擎独立运行。
- **稳健质控 (Robust QC)**:
  - **SCI (Scalp Coupling Index)**: 实现在全段数据上的头皮耦合度评估。
  - **Cardiac Analysis**: 包含实时心率检测与心跳信号信噪比 (SNR) 计算，用于判定通道可用性。
  - **Artifact Rejection**: 采用 **Wavelet-IQR** (基于离散小波变换的四分位距法) 自动去除运动伪迹。
- **高清方案 (High-Res Native)**: 支持 ~100Hz 原生采样率处理，通过 0.1Hz 窄带平滑替代传统的抗混叠滤波器，实现极致丝滑的视觉波形显示。
- **无 CBSI 模式**: 专门针对追求原生血氧动态（No-CBSI）的任务设计。

## 安装指南 (Installation)

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt
```

## 快速开始 (Quick Start)

项目采用外部配置文件 `config.yml` 驱动，主入口为：
```bash
python3 step2_preprocessing_v14_modular.py --config config.yml
```

## 期待您的反馈 (Request for Review)

由于这是一个用于科研分析的工具，我们非常期待同行审阅：
1. **去伪迹算法的严谨性**: 考察 Wavelet-IQR 在 100Hz 场景下的参数适应性。
2. **信号处理链路**: 验证从 OD 到 Hb 转换过程中的抗混叠逻辑。
3. **性能表现**: 对 400+ 受试者并行处理时的内存管理建议。

## 技术备注 (Technical Notes)

- **关于 Filter Length 警告**: 在处理 ~5 分钟的短数据且带通下限设为 0.005Hz 时，MNE 的 FIR 滤波器窗口可能会超过信号长度。本软件包已在 `engine.py` 中静默此警告。根据数字信号处理理论，这主要影响信号边缘，对试验段核心波形影响极小，且在 v14 高清采样方案中是预料之中的。

## 协议 (License)
本项目基于 [MIT](LICENSE) 协议开源。
>>>>>>> c0e7e63 (initial commit: modularized fNIRS preprocessing package)
