<div align="center">

# Crystra AI 专版 (`AI-0.3.0`)

**开源晶体衍射全谱精修引擎、交互式桌面工作台与物理约束 AI Coach**

*声明式 `.inp` 脚本建模 · C++20 / OpenMP 原生加速 · PyQt6 + OpenGL 桌面端 · 多厂商 API AI Coach 与智能操作员*

[![AI Release](https://img.shields.io/badge/AI%20%E7%89%88%E6%9C%AC-AI--0.3.0-7c3aed?style=flat-square)](https://github.com/louco999/crystra/releases/tag/AI-0.3.0)
[![Classic Release](https://img.shields.io/badge/%E7%BB%8F%E5%85%B8%E7%89%88-v0.3.0-4f46e5?style=flat-square)](https://github.com/louco999/crystra/releases/tag/v0.3.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-10b981?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3b82f6?style=flat-square)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-64748b?style=flat-square)](#多系统安装指南)

[English](./README.md) · **简体中文** · [🤖 AI Coach 使用指南](./docs/AI_COACH_GUIDE.md) · [🧠 独立 AI Skill 包 (`SKILL.md`)](./skills/crystra/SKILL.md) · [📘 完整用户说明书 (English)](https://louco999.github.io/crystra/manual/) · [📂 分类示例库 (38例)](./examples/README.md)

<br/>

<img src="site/assets/images/workbench_ai.png" alt="Crystra AI-0.3.0 交互式晶体学精修桌面工作台与物理约束 AI Coach" width="94%"/>

</div>

---

## 项目简介

**Crystra**（*Crystallographic Refinement & Analysis*）是一款面向粉末与单晶衍射分析的开源科学计算软件，将**声明式 `.inp` 建模语言**、**符号代数自动微分引擎**、**可选 C++20 / OpenMP 原生算子内核**与 **PyQt6 + PyOpenGL 交互式桌面工作台**整合在同一套开源架构内。

同一份 `.inp` 精修脚本可在命令行（`crystra` / `python -m crystra`）、Python API 与桌面端（`crystra-gui`）之间无缝复用。启用 C++20 原生扩展后，常见实验室 Rietveld 与定量相分析算例相比纯 Python 与 GSAS-II 可提速 **2.3×–50.4×**；在未安装 C++ 编译器的环境中，软件自动回退到纯 Python / NumPy / SciPy 引擎并保持数值一致。

> **`AI-0.3.0` AI 专版 — 物理约束 AI Coach + 多厂商 API 直接操控 + 内置/可导出 Crystra Skill**（与经典版 [`v0.3.0`](https://github.com/louco999/crystra/releases/tag/v0.3.0) 双轨并行维护，互不覆盖，Windows 端支持并行共存安装）：
> - **多厂商大模型 API 即插即用**：支持 **Google Gemini**、**OpenAI**、**DeepSeek**、**通义千问 Qwen (DashScope)**、**Anthropic Claude**、**自定义 OpenAI 兼容接口**（Kimi / 智谱 GLM / OpenRouter / vLLM）及**本地 Ollama**（纯 Python 标准库实现，零重依赖）。
> - **确定性物理合理性与键价和（BVS）实时监视器（完全离线可用）**：每次同步或精修后自动检验 `Beq` 合理范围、`occ`–`Beq` 同步精修陷阱、零点偏移/背景阶数、对称展开原子间距、**Shannon 离子半径**、**Brown–Altermatt 键价和（BVS）**及残差未指标化杂相峰。
> - **三大工作模式**：**Socratic Coach**（严格遵循 JCE 论文四条确定性护栏，只读引导不盲目一键全精修）、**Explainer & Q&A**（解释报错、界面菜单与 `.inp` 语法）、**AI Operator**（经语法校验的 `.inp` 补丁预览/应用与撤销、直接运行精修、打开视图与精修后自动物理复检）。
> - **内置与可导出 Crystra Skill 知识包**：内置 5 个紧凑晶体学 Skill 模块并附带独立 [`skills/crystra/SKILL.md`](./skills/crystra/SKILL.md)（支持 `crystra skill export` 导出给外部 AI 智能体使用）。详见 👉 **[AI Coach 完整指南](./docs/AI_COACH_GUIDE.md)**。

---

## `v0.3.0` 完整核心功能

- **Rietveld 晶体结构精修**：恒定波长 X 射线与中子粉末衍射、多相/多谱图（`xdd`）联合精修、**基本参数法（FPA）**物理卷积峰形、TCHZ / PV / Split-PV / Pearson VII 经验峰形、March–Dollase 与球谐函数择优取向、吸收/零点/样品偏离校正。
- **Pawley & Le Bail 全谱分解**：无结构模型的峰位与强度提取（`hkl_Is`、`lebail 1`、`d_Is`、`xo_Is`、`fit_obj`、`yobs_eqn`）。
- **定量相分析（QPA）**：Hill–Howard MVW 法、Brindley 球形微吸收校正、内标/非晶相定量（`weight_percent_amorphous`）、K-Factor 法以及内联符号代数质量平衡约束。
- **微观结构与 WPPM**：Double-Voigt 晶粒尺寸（`LVol-IB` / `LVol-FWHM`）、微应变、Stephens 各向异性宽化，以及 **WPPM 全粉末图谱建模（`WPPM_Sphere_Ln_Normal`）**。
- **粉末指标化与单晶精修**：LSI / *Lp*-Search 粉末指标化（含零点偏移与空间群消光筛选）；HKL4 / HKLF4 单晶精修（各向异性热参数、Flack 绝对构型参数与孪晶）。
- **从头解结构、刚体与几何约束**：双空间**电荷翻转（Charge Flipping）**、**模拟退火（`Auto_T`）与 GRS-MD**、Z-矩阵 / 笛卡尔刚体、键长/键角/共面约束与惩罚项、三维傅里叶差值电子密度图。
- **对分布函数（PDF / *G*(*r*)）**：实空间全散射精修（`pdf_data`、`pdf_zero`、`pdf_convolute`、仪器阻尼包络 $Q_{\text{damp}}$ 与关联热运动）。
- **磁结构与非恒定波长几何**：全部 1,651 个 **Shubnikov 磁空间群**（`mag_space_group`、`mag_only`、`MM_CrystalAxis_Refine`）、多探测器银行**中子飞行时间（`TOF_XYE`）**、多色 **Laue** 与能量色散 **EDXRD**。
- **堆垛层错与平面无序**：显式超胞与 Markov 转移矩阵层序建模（`generate_stack_sequences`、`Transition`、`match_transition_matrix_stats`）。
- **PyQt6 + OpenGL 交互式桌面端（`crystra-gui`）**：
  - 精修过程拟合曲线**实时动态刷新**（零额外算子开销）
  - 语法高亮 `.inp` 编辑器，支持一键 **Send & Run** 与无损位置映射 `.out` 回写
  - 内置 10 大类 37 个分类示例菜单（**`File → Open Example`**）
  - 同步参数树与可筛选参数表、寻峰工具、CIF 导入向导、新建精修向导、刚体编辑器
  - 原生 PyOpenGL 三维晶体结构与配位多面体实时渲染、二维瀑布图、参数相关性矩阵、物相质量分数饼图，以及出版级 SVG / PDF / 300 DPI PNG / DOCX / CIF / FCF 导出

---

## 分类示例库（10 大类 · 37 个已验证原创示例）

仓库 [`examples/`](./examples/README.md) 目录提供 **100% Apache-2.0 原创示例数据集**，按晶体学任务分为 10 个编号大类，已在 C++20 与纯 Python 双后端全部通过回归验证：

| 类别 | 目录 | 包含示例 |
| :--- | :--- | :--- |
| **01. Rietveld 精修** | [`examples/01_rietveld/`](./examples/01_rietveld/) | 刚玉 FPA、$\alpha$-石英 TCHZ、水镁石择优取向（March–Dollase）、同步辐射毛细管 $+\mu R$ 吸收、$\text{SrTiO}_3$ 五温度参数化热膨胀联合精修 |
| **02. 定量相分析 QPA** | [`examples/02_quantitative_qpa/`](./examples/02_quantitative_qpa/) | 三相 FPA 定量（48/32/20 wt%）、内标法非晶定量（30 wt%）、外标 $K$-Factor 绝对定量（45/30/25 wt%） |
| **03. Pawley / Le Bail 与单峰拟合** | [`examples/03_pawley_lebail/`](./examples/03_pawley_lebail/) | 刚玉 Pawley（`hkl_Is`）、金红石 Le Bail（`lebail 1`）、重叠三峰单峰分解（`xo_Is`） |
| **04. 微结构与 WPPM** | [`examples/04_microstructure_wppm/`](./examples/04_microstructure_wppm/) | 纳米 $\text{CeO}_2$ 尺寸与微应变、WPPM 对数正态球体分布、Stephens 各向异性微应变 |
| **05. 指标化与单晶** | [`examples/05_indexing_single_crystal/`](./examples/05_indexing_single_crystal/) | 立方硅 LSI 指标化、四方金红石 LSI 指标化、刚玉单晶 HKLF4、单晶各向异性热椭球 ADPs ($U_{ij}$) |
| **06. 解结构、模拟退火与刚体** | [`examples/06_structure_solution_rigid/`](./examples/06_structure_solution_rigid/) | **模拟退火全家桶**（无机 $\text{PbSO}_4$ `Auto_T`、有机刚体 Z-矩阵 SA、快速 `Decompose` SA、动态占位合并 `occ_merge` SA）、电荷翻转、键长约束、Z-矩阵刚体、纯几何能量最小化（`only_penalties` + `AI_Anti_Bump`） |
| **07. PDF 对分布函数** | [`examples/07_pdf_total_scattering/`](./examples/07_pdf_total_scattering/) | 块体 $\text{CeO}_2$ 实空间 $G(r)$、**实空间 PDF 模拟退火解结构（`Auto_T`）**、3.2 nm 纳米颗粒球形包络 PDF |
| **08. 磁结构、中子与 Laue** | [`examples/08_magnetic_and_tof/`](./examples/08_magnetic_and_tof/) | 双银行中子 TOF（$\text{CeO}_2$）、$Pnma$ 反铁磁体（BNS `62.441`）、X 射线 + 恒波中子联合精修（$\text{BaTiO}_3$）、白光中子 Laue（`.hkl-lam`） |
| **09. 堆垛层错无序** | [`examples/09_stacking_faults/`](./examples/09_stacking_faults/) | FCC/HCP 密排堆垛层错、2H-Co HCP 形变层错 |
| **10. 通用曲线拟合与全局优化** | [`examples/10_general_fitting/`](./examples/10_general_fitting/) | 通用非线性曲线拟合（`fit_obj` 拉曼双峰）、手动温度表模拟退火全局优化（2D Rastrigin） |

完整示例参数、命令行与预期 $R_{\mathrm{wp}}$ 见 [`examples/README.md`](./examples/README.md)。

---

## 多系统安装指南

Crystra 支持 **Windows**、**macOS（Apple Silicon M 系列与 Intel）** 和 **Linux**，需 **Python 3.11–3.13**。更详尽的编译与排错步骤请参见英文说明书 **[Installation Guide (English)](https://louco999.github.io/crystra/manual/installation.html)**。

### Windows（10 / 11 x64）

**方式一：图形化一键安装包（最推荐 — 无需 Python、无需命令行，双击即用）**
1. **AI 专版（`AI-0.3.0`，可与经典版并存安装）**：前往 [AI-0.3.0 Release](https://github.com/louco999/crystra/releases/tag/AI-0.3.0) 下载 **[`Crystra-AI-0.3.0-Windows-x64-Setup.exe`](https://github.com/louco999/crystra/releases/download/AI-0.3.0/Crystra-AI-0.3.0-Windows-x64-Setup.exe)** 或免安装绿色版 **[`Crystra-AI-0.3.0-Windows-x64-Portable.zip`](https://github.com/louco999/crystra/releases/download/AI-0.3.0/Crystra-AI-0.3.0-Windows-x64-Portable.zip)**。
2. **经典版（`v0.3.0`，不含 AI Coach 侧边栏）**：前往 [v0.3.0 Release](https://github.com/louco999/crystra/releases/tag/v0.3.0) 下载。
3. 双击安装无需管理员权限，自动创建快捷方式，内置 PyQt6 + OpenGL 桌面端、AI Coach 物理监视器、C++20/OpenMP 原生核心及全部示例（打开软件后点击 **`File → Open Example`** 或 **`AI → Open AI Coach Teaching Case`**）。

**方式二：Python 预编译 C++20 原生 Wheel（适合习惯命令行 / Python 自动化脚本的用户，Python 3.12 x64）**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-cp312-cp312-win_amd64.whl
```

**方式三：纯 Python 通用 Wheel（Python 3.11 / 3.12 / 3.13）**
```powershell
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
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
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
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
pip install https://github.com/louco999/crystra/releases/download/v0.3.0/crystra-0.3.0-py3-none-any.whl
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
crystra run examples/01_rietveld/corundum_fpa/corundum_fpa.inp

# 运行内置三相定量相分析示例（刚玉 + 金红石 + 锆石）
crystra run examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp

# 运行实空间 PDF 对分布函数示例（CeO2）
crystra run examples/07_pdf_total_scattering/ceo2_pdf_gr/ceo2_pdf.inp

# 启动 PyQt6 + OpenGL 交互式桌面工作台
crystra-gui examples/02_quantitative_qpa/multiphase_qpa/multiphase_quant.inp
```

---

## 全功能支持矩阵（`v0.3.0`）

| 模块 / 功能 | 当前状态 | 首次发布版本 |
| :--- | :---: | :---: |
| Rietveld 精修（CW X 射线/中子、FPA / TCHZ / PV） | ✅ 已支持 | `v0.1.0` |
| Pawley & Le Bail 全谱分解 | ✅ 已支持 | `v0.1.0` |
| 定量相分析（Hill–Howard / Brindley / 内标非晶 / K-Factor / 符号约束） | ✅ 已支持 | `v0.1.0` |
| 微结构分析（晶粒尺寸 / 微应变 / Stephens 各向异性） | ✅ 已支持 | `v0.1.0` |
| 粉末指标化（LSI / *Lp*-Search）与单晶精修 | ✅ 已支持 | `v0.1.0` |
| 刚体 / Z-矩阵、几何约束与傅里叶电子密度图 | ✅ 已支持 | `v0.1.0` |
| PyQt6 + OpenGL 桌面端与多格式出版导出 | ✅ 已支持 | `v0.1.0` |
| 堆垛层错（Stacking Faults）平面无序建模 | ✅ 已支持 | **`v0.2.0`** |
| 对分布函数（PDF / *G*(*r*)）全散射精修 | ✅ 已支持 | **`v0.2.0`** |
| 电荷翻转与模拟退火（`Auto_T`）/ GRS-MD 从头解结构 | ✅ 已支持 | **`v0.2.0`** |
| WPPM 全粉末图谱建模 | ✅ 已支持 | **`v0.2.0`** |
| 磁结构精修（1,651 个 Shubnikov 磁空间群 / *k*-矢量） | ✅ 已支持 | **`v0.2.0`** |
| 飞行时间中子（TOF）、Laue 与 EDXRD | ✅ 已支持 | **`v0.2.0`** |
| 超大规模参数化 3D 多相曲面精修（>50 相） | ✅ 已支持 | **`v0.2.0`** |

---

## 开源协议与引用

本项目采用 **[Apache-2.0 开源协议](./LICENSE)**，第三方组件声明见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。

若 Crystra 对您的科研工作有所帮助，欢迎引用：
```bibtex
@software{crystra2026,
  title   = {Crystra: An Open-Source C++20/Python Crystallographic Refinement Engine and Desktop Workbench},
  author  = {Louco and Crystra Contributors},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/louco999/crystra}
}
```
