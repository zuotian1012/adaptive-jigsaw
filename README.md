# Adaptive Jigsaw

基于 Zolver 和 JigShape 数据的拼图重建研究，探索颜色与形状匹配的自适应融合。
目标是在共同的数据和求解流程下，对比原始 Zolver、固定权重融合与自适应权重融合，评价位置准确率、邻接准确率、整图成功率及运行耗时。

**当前阶段：项目骨架已建立，Zolver 源码已引入；数据适配、批量求解、训练与评价尚未实现，没有正式实验结果。**
以下状态以本目录中的实际文件为准。

## 当前状态

| 内容 | 实际状态 |
| --- | --- |
| Zolver 源码 | 位于 `third_party/Zolver/`，包含 GUI、命令行入口、示例图片和原许可证；尚未验证当前环境下的运行情况 |
| 实验配置 | 三个 YAML 模板已建立，尚未接入执行逻辑，部分设置为 `null` |
| JigShape 数据 | 下载脚本为占位；本项目 `data/` 只有 `.gitkeep` |
| 数据读取与预处理 | `jigshape.py`、`prepare.py` 仅有模块说明，尚未实现白底转换、去编号和碎片 ID 映射 |
| 颜色与形状特征 | 新包中的模块为占位，尚未封装 Zolver 的相关实现 |
| 固定／自适应评分 | 模块为占位，尚未实现或接入求解器 |
| 权重网络与训练 | 模块、脚本为占位，网络输入、结构和训练目标尚待确定 |
| 批量基线与布局导出 | 求解器适配模块和脚本为占位 |
| 评价指标 | 模块和脚本为占位，尚不能评价预测文件 |
| 测试与运行产物 | `tests/`、`checkpoints/`、`runs/` 只有 `.gitkeep`，没有测试用例、检查点或实验输出 |

## 研究方案

计划依次完成以下三组实验，使用一致的数据划分、预处理和评价规则：

1. **原始 Zolver**：保留当前源码的原始评分和求解逻辑，建立可复核的基线。
2. **固定权重融合**：定义颜色与形状匹配代价及归一化方式，用固定权重组合。
3. **自适应权重融合**：由小型网络输出融合权重，将匹配代价接入 Zolver。

当前 Zolver 的 `generated_edge_compute` 使用颜色距离乘以长度差和形状差修正项；
`real_edge_compute` 先检查边长相似性，再计算颜色距离。
因此，原始基线与计划中的固定权重融合是两种独立设置，不能互相替代。
实现见 [Distance.py](third_party/Zolver/Puzzle/Distance.py)。

网络输入、权重生成粒度、监督信号和损失函数尚未确定。自适应融合是否有效需要通过实验验证。

## 环境准备

在项目根目录执行以下 PowerShell 命令，创建虚拟环境并安装当前依赖清单：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

当前依赖包括 NumPy、SciPy、OpenCV、Matplotlib、PyQt5、Numba 和 PyYAML，尚未包含训练框架。
Python 与依赖的兼容组合仍需实际验证并记录。
本项目没有 `pyproject.toml` 或 `setup.py`，目前不支持 `pip install -e .`。

## 运行入口与限制

### Zolver 源码入口

GUI 入口位于 `third_party/Zolver/main.py`。安装依赖后可按以下方式尝试启动：

```powershell
Push-Location third_party/Zolver
& ..\..\.venv\Scripts\python.exe main.py
Pop-Location
```

这只是源码入口的启动方式，尚未在当前环境验证 GUI 启动和完整求解。
示例图片位于 `third_party/Zolver/resources/jigsaw-samples/`。
上游说明见 [Zolver README](third_party/Zolver/README.md)。

源码还包含 `main_no_gui.py`，其中调用了 `multiprocessing.set_start_method("fork")`，
该入口需要处理 Windows 兼容性后再验证。当前尚无可用的 JigShape 批量运行入口。

### 研究项目脚本

以下文件均为占位入口。直接执行会输出“尚未实现”并以非零状态退出，不会下载数据或生成实验结果：

| 脚本 | 计划用途 |
| --- | --- |
| `scripts/download_jigshape.py` | 获取 JigShape 数据 |
| `scripts/prepare_data.py` | 输入适配及碎片 ID 映射保存 |
| `scripts/run_baseline.py` | 批量运行原始 Zolver 并导出预测布局 |
| `scripts/train.py` | 训练自适应权重网络 |
| `scripts/evaluate.py` | 计算预测布局的评价指标 |

目前尚未实现 `--config`、`--check`、`--predictions` 等参数的解析，预测 JSON 格式也尚未确定。

## 配置与目录

`configs/baseline.yaml`、`configs/fixed_weight.yaml`、`configs/adaptive_weight.yaml` 分别预留三组实验设置。
配置中的路径约定相对于项目根目录，`null` 表示待确定设置；固定权重 `0.5 / 0.5` 只是初始示例。
当前配置写作 `third_party/zolver`，实际目录名为 `third_party/Zolver`，在区分大小写的环境运行前需统一。

```text
configs/                 三组实验配置模板
src/adaptive_jigsaw/
  data/                  数据读取与预处理占位模块
  features/              颜色与形状特征占位模块
  matching/              固定与自适应评分占位模块
  models/                权重网络占位模块
  solvers/               Zolver 适配占位模块
  evaluation/            评价指标占位模块
scripts/                 尚未实现的命令行入口
third_party/Zolver/      已引入的 Zolver Git 仓库、示例资源和许可证
tests/                   测试预留目录
docs/                    基线修改记录模板、实验协议草案
data/                    本地数据预留目录
checkpoints/             本地模型权重预留目录
runs/                    本地日志、预测和结果图预留目录
```

`.gitignore` 已忽略 `data/`、`checkpoints/`、`runs/` 中的内容，仅保留 `.gitkeep`。
根目录不存在 `main.py`、`GUI/`、`Img/`、`Puzzle/`，这些文件位于 Zolver 子目录中。

## 源码来源与实验记录

当前本地 Zolver 仓库记录：

- 配置的 `origin`：[Gitee Zolver 仓库](https://gitee.com/zuotian1012/Zolver)。这是本地 Git 远程记录，尚未另行核验与原作者上游的关系。
- 当前提交：`c1bfa2f3a2cf75a38a1fbc7480d41d518884e658`。
- 本次核对时，Zolver 工作区无未提交修改。
- 保留的许可证：[MIT License](third_party/Zolver/LICENSE)。

当前没有独立的 `third_party/UPSTREAM.json` 或 `UPSTREAM.md` 记录文件。
[基线修改记录](docs/baseline_changes.md) 仍是初始模板，其中“尚未引入 Zolver”的描述已过时，待后续同步；
[实验协议](docs/experiment_protocol.md) 为草案，数据划分、计时和指标细节尚未落实。
JigShape 的下载来源、版本及标签格式将在实现数据读取前核验并记录。

## 下一步

1. 核验 Zolver 来源与运行环境，同步兼容修改和版本记录。
2. 获取一个 JigShape 样本，实现输入适配并保留碎片 ID 对应关系。
3. 打通“单张样本 → 原始求解 → 预测布局导出 → 指标计算”的完整流程。
4. 加入有效的回归测试，扩展批量基线并冻结实验协议。
5. 实现固定权重融合，再实现和训练自适应权重网络，完成对照实验。
