# Adaptive Jigsaw

固定朝向拼图求解。系统用 CNN 提取碎片边缘特征，结合颜色与形状完成初步拼接。发现邻接关系冲突时，系统会重新搜索布局，必要时重新提取轮廓。

[论文 PDF](docs/adaptive-jigsaw.pdf) · [半量实验说明与复现步骤](half-run.md) · [九种方案成绩](experiments/separated/half/scores.md) · [纠错案例分析](experiments/separated/half/report.md) · [逐题明细](experiments/separated/half/cases.csv)

## 半量训练结果

主训练处理了 44,992 / 89,968 题。使用该检查点在与 Zolver 相同的 1,500 道 JigShape 拼图上评测，完整方案拼对 **1,446 题（96.40%）**。下表统计整图正确数，要求每块碎片的身份和位置都正确，失败题计入分母。

| 方法 | 4×4 | 8×8 | 16×16 | 整图正确率 |
|---|---:|---:|---:|---:|
| Zolver 基线 | 450/500 | 268/500 | 90/500 | 53.87% |
| CNN 固定融合 | 497/500 | 483/500 | 450/500 | 95.33% |
| 门控 CNN 全搜索 | 496/500 | 482/500 | 451/500 | 95.27% |
| 门控 CNN + 选择性复核 + 轮廓重看 | 500/500 | 489/500 | 457/500 | **96.40%** |

与使用同一网络的门控全搜索相比，完整方案多拼对 17 题。与 Zolver 的比较还包含感知、约束和搜索方式的变化。训练已按源图排除这 500 个测试来源，部分测试题曾用于早期方案分析。

[模型与评测记录](experiments/separated/half/) · [训练与评测代码](experiments/) · [网络与求解器](AutoJigsaw-mini/) · [数据隔离核验](experiments/separated/verified.json)

## Zolver 基线

以下记录原始基线的实现、环境与复现方式。神经网络实验有独立的[依赖与运行说明](half-run.md)。

**研究范围：只研究固定朝向碎片的拼图算法。后续 baseline 统一指绿色主体框架适配后的原始评分版本 `mask-frame-v1`；固定权重、自适应权重共用相同输入、框架和求解约束。框架识别修正是实验基础，不作为算法改进点，也不再使用旧框架结果作对照。**

当前 baseline 已于 2026-11-01 全部完成：4×4、8×8、16×16 各 500 张，共 1500 条结果通过逐张复核。位置准确率分别为 92.06%、60.66%、23.87%，整图成功率分别为 90.00%、53.60%、18.00%。失败与超时均保留在分母中。详见 [baseline 最终报告与图集](docs/frame500_baseline.md)。

同伴从新环境复现请按 [复现说明](docs/reproduction.md) 操作：获取固定子模块并应用补丁、安装锁定依赖、下载划分索引与固定数据、先验证 8 张小批，再运行三组各 500 张。仓库提供 [精简结果与图集](docs/results/mask-frame-v1/README.md)，无需作者本地 `runs/` 也能阅读主要证据。

后续 [错配分析](docs/mismatch_analysis.md) 已完成：检查全部 1500 条结果，并对 12 张分层样本补算 76930 个候选边对。定位到回退步骤的重复占位、边框阶段的早期错配，以及诊断样本中现有形状项缺少区分能力的问题。本次仅分析，未更改 baseline 或求解策略。

运行新套件：`.venv/Scripts/python.exe scripts/run_frame_baselines.py`。中断后使用 `--resume runs/frame-suite-实际目录`，仍在运行时不要重复启动。

## 基线已验证的能力

| 内容 | 实际状态 |
| --- | --- |
| 环境 | Windows 11 / Python 3.11.8，项目可编辑安装和 `pip check` 通过；运行依赖已锁定 |
| Zolver | 固定提交的 Git 子模块，新增可选固定朝向补丁；默认原始分支保留 |
| 冒烟求解 | 自带 `parpaing6.png` 完成 6 块提取和放置，导出日志、原始布局和重建图；无准确率结论 |
| 运行隔离 | 独立子进程、运行目录及缓存；3 秒超时与进程树回收已验证 |
| JigShape 下载 | 原有 8 张及新增 500 张训练输入；固定 revision、逐文件校验；新批仅取 layout 与独立评价标签 |
| 样本检查 | 500 张均通过文件与可见编号核验，目标标签可独立评价；全部属于官方 train，排除原有 8 张 |
| 输入预处理 | 4×4、8×8、16×16 分别有 8、12、23 张连通性检查失败，单独保留；编号模板精确匹配，尚无通用 OCR |
| 身份映射 | 通过输入掩膜 IoU 唯一对应，不依赖轮廓顺序；沿用 0.95 阈值，歧义或不足明确失败 |
| 单样本 baseline | 原始评分与求解完成 16 块放置，导出统一预测、原始几何和诊断图 |
| 独立评价 | 位置、方向邻接、位置型整图指标及布局校验；固定朝向主结果与整体旋转补充结果分开 |
| 几何放置 | 从输入掩膜推断等尺寸格子，按预测行列纯平移；输出端点诊断、空缺/重叠统计和前后对照 |
| 小批基线 | 当前框架模式下 8 张开发样本全部拼对，已核验纯平移 |
| 自动测试 | 61 项通过，覆盖框架切边、身份、评价、断点续跑及套件协调 |
| 当前 baseline | 三组各 500 张完成并全量复核；整图依次 450/500、268/500、90/500；成功导出全部通过纯平移检查 |
| 后续模块 | 原基线未包含通用 OCR、固定/自适应评分与训练 |

证据见 [第一工作包验证记录](docs/first_step_validation.md)、[输入适配记录](docs/data_preparation.md) 和 [首张 baseline 报告](docs/single_sample_baseline.md)。本地运行产物位于 `runs/`，原始及处理后数据位于 `data/`，均不纳入 Git。

## 基线环境准备

在项目根目录执行，推荐 CPython 3.11：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py311.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
```

`requirements.txt` 保存依赖范围，`requirements-win-py311.lock.txt` 保存本次实际验证的精确版本。
尚未验证其他 Python 或操作系统组合。神经网络训练使用独立环境。

## 基线实验入口

输入已准备好的本机，使用以下套件完成三种尺寸各 500 张、逐张评价和全量复核。仍在运行时不要重复启动。

```powershell
.venv/Scripts/python.exe scripts/run_frame_baselines.py
# 中断且原进程退出后恢复
.venv/Scripts/python.exe scripts/run_frame_baselines.py --resume runs/frame-suite-实际目录
```

单样本同样必须显式使用当前框架模式：

```powershell
.venv/Scripts/python.exe scripts/run_baseline.py --prepared data/prepared/JigShape/c2eda5dcdbee423c/sample.json --no-rotation --alignment mask-grid-v2 --edge-extraction mask-frame-v1 --compact-pixels --extract-workers 2 --timeout 600
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

对应清单为 `configs/jigshape_train500_grid4_frame_v1.json`、`configs/jigshape_train500_grid8_frame_v1.json`、`configs/jigshape_train500_grid16_frame_v1.json`。失败样本保留，输入和源码均校验，评价标签只在预测保存后使用。不同尺寸的超时与并行设置见 [实验协议](docs/experiment_protocol.md)。

数据准备入口仍为 `download_jigshape.py`、`prepare_large_baseline.py`、`prepare_multigrid_baseline.py`；已核验的原始文件可复用。默认单样本入口仍保留兼容模式，因此研究实验必须使用上面的显式框架参数或套件清单。

预处理输出目录由输入配置与实现指纹确定；代码或配置变化后，请使用 `prepare_data.py` 新打印的路径。`--regions` 可指定输入区域清单，`--output` 可指定新的输出目录；没有 `--config` 参数。

每次冒烟生成独立 `runs/smoke-<UTC时间>-<标识>/`，成功时包含：

```text
environment.json       环境、输入哈希、源码版本与运行命令
solver.log             上游完整日志
result.json            状态、计时与数量检查
upstream_layout.json   原始坐标与边方向，尚非统一预测契约
reconstruction.png     求解后像素重建图
temp/                  提取过程产物
numba_cache/           本次运行的冷缓存
```

`run_baseline.py` 与 `evaluate.py` 已实现单样本入口，求解器不读取真实标签。输出 `predictions.json`、`coordinate_conversion.json`、`id_layout.png`，评价另存 `metrics.json`。计时排除之前的数据准备和独立评价。
`run_batch_baseline.py` 提供串行小批运行；`run_large_baseline.py` 提供受控并行与续跑。`train.py` 仍是占位入口，尚无训练功能，正式测试集评测尚未开展。

当前方法名为 `zolver_fixed_orientation_mask_frame_v1`，单样本目录以 `baseline-mask-frame-v1-` 开头，包含框架检查与纯平移检查。运行器仅接受固定提交及已登记的补丁，每次运行保存实际补丁；未登记的第三方改动会拒绝执行。框架检查通过不代表已完全消除上游提取与识别误差，具体失败分类见最终报告。

## 数据来源与边界

数据源：[ShawnLi02/JigShape-Train](https://huggingface.co/datasets/ShawnLi02/JigShape-Train)。
固定 revision 与每个文件的校验值见 [样本清单](configs/jigshape_sample.json)。
默认下载位置为 `data/raw/JigShape/train/grid_4x4/DIV2K_0001/`，包含 `layout.png`、`source.png` 和 `ground_truth.json`。
下载器不会覆盖校验失败的已有文件。原始数据保持不变。

该样本的输入区域和可见编号已人工核验并固化在 `configs/jigshape_input_regions.json`；通过原图 SHA 绑定，不能直接套用到其他样本。
已完成白底适配、去编号和身份映射，当前三组实验统一采用绿色主体框架与固定朝向；输入提取异常单独记录，离散布局合法不代表像素重建正确。
原图、正确位置和边类型标签仅用于检查、监督或评价，不能作为原始求解器的输入。

## 源码与配置

Zolver 子模块路径为 `third_party/Zolver/`，提交为 `c1bfa2f3a2cf75a38a1fbc7480d41d518884e658`。
`.gitmodules` 指向原作者 [Kawaboongawa/Zolver](https://github.com/Kawaboongawa/Zolver)，现有本地 origin 仍保留 Gitee 镜像。
来源记录见 [UPSTREAM.json](third_party/UPSTREAM.json)，修改边界见 [兼容记录](docs/baseline_changes.md)，保留原始 [MIT License](https://github.com/Kawaboongawa/Zolver/blob/c1bfa2f3a2cf75a38a1fbc7480d41d518884e658/LICENSE)。
干净递归克隆尚未验证。

三份 YAML 已统一路径大小写并填写提交号，仍是尚未接入执行逻辑的实验模板。
`null` 参数表示待确定，固定 `0.5 / 0.5` 只是起步示例。

原始 `generated_edge_compute` 为颜色距离乘以长度和形状修正项；`real_edge_compute` 为边长筛选后颜色距离。
原始模式不能用线性固定权重代替。新评分的接入须覆盖 `compute_diffs()` 与 `add_to_diffs()`。

上游 GUI 入口为 `third_party/Zolver/main.py`，本次未验证 GUI。
上游 `main_no_gui.py` 仍使用 `fork`，普通分支只构造对象；当前可用入口是本项目的冒烟适配器。

## 原基线的后续计划

1. 根据错配分析，在独立版本中验证回退、重复占位与网格边界保护；保留现有 baseline。
2. 先验证颜色／形状特征的区分能力，再开展固定权重、自适应权重实验；所有方法共用输入、框架和求解约束。
3. 冻结验证集参数选择规则，再开展正式测试集评测；暂不处理提取像素损失。

协作规则见 [agent.md](agent.md)，阶段计划见 [implementation_plan.md](implementation_plan.md)。
