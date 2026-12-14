<div align="center">

# Crystra

**开源晶体衍射全谱精修引擎与跨平台交互式桌面工作台**

*声明式 `.inp` 脚本建模 · 符号自动微分 · C++20 / OpenMP 原生加速 · PyQt6 + OpenGL 桌面端*

[![Release](https://img.shields.io/badge/release-v0.1.0-4f46e5?style=flat-square)](https://github.com/louco999/crystra/releases/tag/v0.1.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-10b981?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3b82f6?style=flat-square)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-64748b?style=flat-square)](#多系统安装指南)

[English](./README.md) · **简体中文** · [🌐 中英双语主页 (GitHub Pages)](https://louco999.github.io/crystra/?lang=zh) · [📘 完整用户说明书 (English)](https://louco999.github.io/crystra/manual/) · [🗺️ 路线图](./ROADMAP.md)

<br/>

<img src="site/assets/images/workbench.png" alt="Crystra 交互式晶体学精修桌面工作台" width="92%"/>

</div>

---

## 项目简介

**Crystra**（*Crystallographic Refinement & Analysis*）是一款面向粉末与单晶衍射分析的开源科学计算软件，将**声明式 `.inp` 建模语言**、**符号代数自动微分引擎**、**可选 C++20 / OpenMP 原生算子内核**与 **PyQt6 + PyOpenGL 交互式桌面工作台**整合在同一套开源架构内。

同一份 `.inp` 精修脚本可在命令行（`crystra`）、Python API 与桌面端（`crystra-gui`）之间无缝复用。启用 C++20 原生扩展后，常见实验室 Rietveld 与定量相分析算例相比纯 Python 与 GSAS-II 可提速 **2.3×–50.4×**；在未安装 C++ 编译器的环境中，软件自动回退到纯 Python / NumPy / SciPy 引擎并保持数值一致。

> **`v0.1.0` 发布范围说明**：首版聚焦**已完全成熟稳定的核心精修与分析功能**。仍在最终验证打磨中的复杂/实验性模块（堆垛层错、PDF 对分布函数、电荷翻转/模拟退火从头解结构、WPPM、磁结构、TOF/Laue/EDXRD、>50 相大型 3D 曲面精修）暂未放入本版，将在后续 **`v0.2.0`** 大版本更新中统一合入。
> 完整使用手册目前统一提供英文版，请参阅 👉 **[User Manual (English)](https://louco999.github.io/crystra/manual/)**。

---

## `v0.1.0` 核心功能一览

- **Rietveld 晶体结构精修**：恒定波长 X 射线与中子粉末衍射、多相/多谱图（`xdd`）联合精修、**基本参数法（FPA）**物理卷积峰形、TCHZ / PV / Split-PV / Pearson VII 经验峰形、March–Dollase 与球谐函数择优取向、吸收/零点/样品偏离校正。
- **Pawley & Le Bail 全谱分解**：无结构模型的峰位与强度提取（`hkl_Is`、`d_Is`、`xo_Is`、`fit_obj`、`yobs_eqn`）。
- **定量相分析（QPA）**：Hill–Howard MVW 法、Brindley 球形微吸收校正、内标/非晶相定量，以及内联符号代数质量平衡约束。
- **微观结构分析**：晶粒尺寸（`LVol-IB` / `LVol-FWHM`）、微应变与 Stephens 各向异性宽化。
- **粉末指标化与单晶精修**：LSI / *Lp*-Search 粉末指标化与空间群消光筛选；HKL4 / HKLF4 单晶精修（各向异性热参数与孪晶）。
- **刚体、几何约束与傅里叶电子密度图**：Z-矩阵 / 笛卡尔刚体、键长/键角/共面约束与惩罚项、三维傅里叶差值电子密度合成。
- **PyQt6 + OpenGL 交互式桌面端（`crystra-gui`）**：
  - 精修过程拟合曲线**实时动态刷新**（零额外算子开销）
  - 语法高亮 `.inp` 编辑器，支持一键 **Send & Run** 与无损位置映射 `.out` 回写
  - 同步参数树与可筛选参数表、寻峰工具、CIF 导入向导、新建精修向导、刚体编辑器
  - 原生 PyOpenGL 三维晶体结构与配位多面体实时渲染、二维瀑布图、参数相关性矩阵、物相质量分数饼图，以及出版级 SVG / PDF / 300 DPI PNG / DOCX / CIF 导出

---

## 多系统安装指南

Crystra 支持 **Windows**、**macOS（Apple Silicon M 系列与 Intel）** 和 **Linux**，需 **Python 3.11–3.13**。更详尽的编译与排错步骤请参见英文说明书 **[Installation Guide (English)](https://louco999.github.io/crystra/manual/installation.html)**。

### Windows（10 / 11 x64）

**方式一：图形化一键安装包（最推荐 — 无需 Python、无需命令行，双击即用）**
1. 前往 [GitHub Releases](https://github.com/louco999/crystra/releases/tag/v0.1.0) 下载 **[`Crystra-0.1.0-Windows-x64-Setup.exe`](https://github.com/louco999/crystra/releases/download/v0.1.0/Crystra-0.1.0-Windows-x64-Setup.exe)**。
2. 双击按向导一路下一步即可安装（默认当前用户安装，无需管理员权限），自动创建**桌面与开始菜单快捷方式**、关联 `.inp` 文件，并完整内置 PyQt6 + OpenGL 桌面端、C++20 / OpenMP 原生加速引擎与内置示例（打开软件后点击 **`File -> Open Example`** 即可一键运行精修）。
3. 如偏好免安装绿色版，也可下载 **[`Crystra-0.1.0-Windows-x64-Portable.zip`](https://github.com/louco999/crystra/releases/download/v0.1.0/Crystra-0.1.0-Windows-x64-Portable.zip)**，解压后直接双击 `Crystra.exe` 运行（同目录亦附带命令行版 `crystra-cli.exe`）。

**方式二：Python 预编译 C++20 原生 Wheel（适合习惯命令行 / Python 自动化脚本的用户，Python 3.12 x64）**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-cp312-cp312-win_amd64.whl
```

**方式三：纯 Python 通用 Wheel（Python 3.11 / 3.12 / 3.13）**
```powershell
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
```

**方式四：源码安装并自行编译 C++20 加速内核（MSYS2 Clang64 或 MSVC）**
```powershell
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

### macOS（Apple Silicon M1–M4 与 Intel）

**开箱即用安装（纯 Python 引擎）：**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
```

**可选启用 C++20 / OpenMP 原生加速（通过 Homebrew）：**
```bash
brew install cmake ninja eigen libomp
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

### Linux（Ubuntu / Debian / Fedora / 超算集群）

**1. 如需使用桌面端 `crystra-gui`，先安装 Qt6 / OpenGL 运行库：**
```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y libgl1 libegl1 libxkbcommon0 libxcb-cursor0

# Fedora / RHEL
sudo dnf install -y mesa-libGL mesa-libEGL libxkbcommon xcb-util-cursor
```

**2. 安装 Crystra：**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install https://github.com/louco999/crystra/releases/download/v0.1.0/crystra-0.1.0-py3-none-any.whl
```

**3. 可选编译 C++20 / OpenMP 原生加速：**
```bash
# Ubuntu / Debian: sudo apt install -y build-essential cmake ninja-build libeigen3-dev libomp-dev
# Fedora / RHEL:   sudo dnf install -y gcc-c++ cmake ninja-build eigen3-devel libomp-devel
git clone https://github.com/louco999/crystra.git
cd crystra
pip install -e ".[native]"
python tools/build_native.py --verify
```

> **无图形界面服务器 / HPC**：可直接在 SSH 终端中运行 `crystra run` / `crystra batch`；任意系统如需强制切换纯 Python 后端，设置环境变量 `CRYSTRA_DISABLE_NATIVE=1` 即可。

---

## 快速上手

```bash
# 检查版本、系统环境与 C++20 加速状态
crystra info

# 运行内置刚玉 FPA Rietveld 示例
crystra run examples/corundum_fpa/corundum_fpa.inp

# 运行内置三相定量相分析示例（刚玉 + 磁铁矿 + 锆石）
crystra run examples/multiphase_qpa/multiphase_quant.inp

# 启动 PyQt6 + OpenGL 交互式桌面工作台
crystra-gui examples/multiphase_qpa/multiphase_quant.inp
```

---

## 功能版本规划（`v0.1.0` vs `v0.2.0`）

| 模块 / 功能 | `v0.1.0` 状态 | 计划版本 |
| :--- | :---: | :---: |
| Rietveld 精修（CW X 射线/中子、FPA / TCHZ / PV） | ✅ 已包含 | `v0.1.0` |
| Pawley & Le Bail 全谱分解 | ✅ 已包含 | `v0.1.0` |
| 定量相分析（Hill–Howard / Brindley / 内标 / 符号约束） | ✅ 已包含 | `v0.1.0` |
| 微结构分析（晶粒尺寸 / 微应变 / Stephens 各向异性） | ✅ 已包含 | `v0.1.0` |
| 粉末指标化（LSI / *Lp*-Search）与单晶精修 | ✅ 已包含 | `v0.1.0` |
| 刚体 / Z-矩阵、几何约束与傅里叶电子密度图 | ✅ 已包含 | `v0.1.0` |
| PyQt6 + OpenGL 桌面端与多格式出版导出 | ✅ 已包含 | `v0.1.0` |
| 堆垛层错（Stacking Faults）平面无序建模 | 🚧 后续大更新合入 | `v0.2.0` |
| 对分布函数（PDF / *G*(*r*)）全散射精修 | 🚧 后续大更新合入 | `v0.2.0` |
| 电荷翻转与模拟退火（`Auto_T`）/ GRS-MD 从头解结构 | 🚧 后续大更新合入 | `v0.2.0` |
| WPPM 全粉末图谱建模 | 🚧 后续大更新合入 | `v0.2.0` |
| 磁结构精修（Shubnikov 磁空间群 / *k*-矢量） | 🚧 后续大更新合入 | `v0.2.0` |
| 飞行时间中子（TOF）、Laue 与 EDXRD | 🚧 后续大更新合入 | `v0.2.0` |
| 超大规模参数化 3D 多相曲面精修（>50 相） | 🚧 后续大更新合入 | `v0.2.0` |

---

## 开源协议与引用

本项目采用 **[Apache-2.0 开源协议](./LICENSE)**，第三方组件声明见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。

若 Crystra 对您的科研工作有所帮助，欢迎引用：
```bibtex
@software{crystra2026,
  title   = {Crystra: An Open-Source C++20/Python Crystallographic Refinement Engine and Desktop Workbench},
  author  = {Louco and Crystra Contributors},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/louco999/crystra}
}
```
