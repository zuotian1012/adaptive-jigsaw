# AutoJigsaw 最小复现包

这是固定朝向 CNN 拼图实验。输入为 JigShape 的打乱布局图及网格尺寸，输出为碎片的行列。已实现 E1 至 E5，包括多步决策 Agent。

## 2026-12-13 优化记录

本分支保留当时在冻结 CNN 上做的五项推理优化。E1 修复重叠和越界，E2 用双向匹配置信度调整接缝代价，E3 检查 2×2 闭环，E4 对可疑区域重新排列，E5 通过多步搜索和回退纠错。

以下命令均在仓库的 `AutoJigsaw-mini` 目录执行。默认启用 E1，添加 `--agent` 可启用全部五项。详见[全量消融报告](reports/2026-12-13/report.md)。

在本版本的 1,000 局验证集上，全部启用后 Fixed 从 956 局提高至 959 局，Gate 从 954 局提高至 957 局。首次评测的 600 局中，两个分支的整图正确数均未增加。

### 后续对照 · 与组内 AutoJigsaw-Pipeline 的关系

这里的组内版本指 `AutoJigsaw-Pipeline` 的 `reasoning_1220`。它先用 CNN 快速拼接，再检查布局是否合法、接缝代价是否接近一对一匹配的理论下界。遇到冲突时，系统会回到打乱的输入图，重新识别轮廓、采样像素，并在原始评分与混合评分两条路径上搜索、回退和比较候选。整个过程无需拼好的参考图。

| 本分支 | 组内已有能力与实现差异 |
|---|---|
| E1 布局合法性 | 组内用硬约束筛掉重复、边框错误或凹凸不兼容的布局。本分支还会将冲突布局重新分配到唯一格位。 |
| E2 双向匹配 | 组内用相对代价和水平、垂直一对一匹配检查邻接冲突。本分支额外要求双方互为首选，并按双方第一、第二候选的分差加权。 |
| E3 闭环一致性 | 重合最直接。组内 `verify_routes` 用绕行三条边的证据验证直接邻接。本分支枚举 Top-3 候选形成的 2×2 闭环，并复核最终布局。 |
| E4 局部重拼 | 组内已有局部交换纠错。本分支按风险选出最多六块碎片，枚举局部排列。 |
| E5 多步规划 | 组内已有正反向束搜索和深度优先回退。本分支从完整布局出发，通过交换、三块换位和双块整体移动进行多步纠错。 |

下表取自组内移植实验 `paired_cuda_500` 和 `validation1000_cuda` 的逐题记录。五档权重按训练进度 1%、10%、24.83%、50.01%、100% 排列。每格为在**原生联合搜索与回退完成后**依次加入 E1 至 E5 时，相对前一步净增加的整图全对题数。各列反映固定顺序下的边际变化。

| 数据集 | E1 | E2 | E3 | E4 | E5 | 全部相对原生联合回退 |
|---|---|---|---|---|---|---|
| 基线 1,500 题 | 全 0 | 0/0/0/0/+1 | 0/0/−1/0/−1 | 0/0/0/0/+1 | 全 0 | 0/0/−1/0/+1 |
| 官方验证 1,000 题 | 全 0 | 0/0/0/+1/0 | 0/0/0/−1/0 | −1/0/0/0/0 | 全 0 | −1/0/0/0/0 |

以半量权重为例，直接增强初拼能把基线集全对数从 1,364 提高到 1,413。组内联合回退已经拼对 1,471 题，再加五项增强仍为 1,471 题。E5 相对 E4 净多放对 245 块碎片，但没有增加完整解出的题数。

因此，组内版本已覆盖大部分相似功能。把这五项优化接在完整推理流程之后，每档整图全对数只变化 −1 到 +1 题，未观察到稳定的额外收益。

### 附表 · AutoJigsaw-Pipeline 原生推理消融

本表来自组内 `reasoning_1220/ablation_native` 的确定性 CUDA 复测，未加入本分支的 E1 至 E5。前面的移植实验使用常规 CUDA，运行设置不同。例如半量权重在基线集上，两次原生联合回退分别拼对 1,472 和 1,471 题。比较增益时只使用同一次实验中的配对结果。

前五个结果列是整图全对题数。仅搜索保留初拼的 Gate 评分，仅重看更新轮廓和像素评分后快速拼接，混合搜索同时启用重看与搜索，联合回退再比较两条评分路径的候选。净增以初拼为起点。EM 为整图全对率，PA 为逐题平均位置准确率。失败题保留在分母中。

#### 官方验证集 · 每档 1,000 题（4×4、8×8、12×12、16×16）

| 训练比例 | 初拼 | 仅搜索 | 仅重看 | 混合搜索 | 联合回退 | 净增 | 最终 EM | 最终 PA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 824 | 923 | 948 | 970 | 970 | +146 | 97.00% | 98.518% |
| 10% | 869 | 941 | 948 | 972 | 972 | +103 | 97.20% | 98.556% |
| 24.83% | 898 | 953 | 957 | 975 | 975 | +77 | 97.50% | 98.605% |
| 50.01% | 919 | 953 | 956 | 975 | 975 | +56 | 97.50% | 98.551% |
| 100% | 920 | 955 | 956 | 973 | 973 | +53 | 97.30% | 98.572% |

#### 基线留出集 · 每档 1,500 题（4×4、8×8、16×16）

| 训练比例 | 初拼 | 仅搜索 | 仅重看 | 混合搜索 | 联合回退 | 净增 | 最终 EM | 最终 PA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 1234 | 1374 | 1439 | 1468 | 1468 | +234 | 97.87% | 99.104% |
| 10% | 1303 | 1402 | 1438 | 1467 | 1467 | +164 | 97.80% | 99.037% |
| 24.83% | 1331 | 1418 | 1444 | 1472 | 1471 | +140 | 98.07% | 99.087% |
| 50.01% | 1365 | 1428 | 1449 | 1471 | 1472 | +107 | 98.13% | 99.120% |
| 100% | 1368 | 1433 | 1448 | 1469 | 1469 | +101 | 97.93% | 99.060% |

#### 半量权重下，各模块还能多拼对多少题

下表固定 50.01% 权重。后四行分别从联合推理中移除一项，再单独补回，其他机制保持开启。各行起点不同，增益不能相加。

| 配对比较 | 官方验证集净增 | 基线留出集净增 |
|---|---:|---:|
| 仅重判形状 | +3 | +19 |
| 形状重判后加入像素 | +34 | +65 |
| 重看后加搜索 | +19 | +22 |
| 联合决策 | 0 | +1 |
| 联合补回闭环 | +1 | -1 |
| 联合补回双起点束搜索 | +1 | +3 |
| 联合补回交换修正 | +2 | 0 |
| 联合补回深搜候选 | +4 | +2 |

[查看五档权重的完整消融表](reports/pipeline-native/tables.md) · [54 种配置的分规格结果](reports/pipeline-native/summary.csv) · [44 组配对比较及置信区间](reports/pipeline-native/effects.csv)

## 安装

在解压后的目录中使用 Python 3.11。以下命令适用于 Windows PowerShell，默认可在 CPU 上运行。

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:MPLBACKEND = 'Agg'
```

样本按清单从 JigShape 数据集的固定提交 `636aee0513ce75488f455555d1ad8f595c5c5044` 逐个获取。下载需要网络。训练只缓存提取后的特征，保存在 `data/mini_cache`。运行目录可自由更换。GPU 训练使用支持 CUDA 的 PyTorch 环境与 `--device cuda`。

## 复现已有模型

```powershell
& $py -B scripts/evaluate_system.py --manifest data/demo.json --checkpoint weights/chosen.pt --static gate --context --output runs/demo
```

`--context` 后留空即选用冻结方案。输出中的 `summary.json` 给出整图拼对数量及平均位置准确率，编号 JSON 给出每题的预测、指标和耗时。三个演示例包含两个完全拼对的实例及火烈鸟 8×8 难例。旧权重在这三个实例上记录为 2/3。

将 `data/demo.json` 换成 `data/test96.json` 可重跑历史 96 个测试实例。原报告为 95/96、位置准确率 99.92%。这批数据已公开分析，适合历史结果复现。评测还原流程存在基于耗时的搜索预算，运行环境改变可能影响个别输出。

下面两条在同一开发记录上重跑固定与自适应融合。第一条还比较直接求和、上下文 MLP 和局部 Transformer。每次运行使用新的输出目录。

```powershell
& $py -B scripts/evaluate_system.py --manifest data/dev48.json --checkpoint weights/chosen.pt --static fixed --context sum mlp transformer --output runs/dev_fixed
& $py -B scripts/evaluate_system.py --manifest data/dev48.json --checkpoint weights/chosen.pt --static gate --context --output runs/dev_gate
```

把权重换成 `weights/pilot_step_768.pt` 可评估历史 128 题试跑的第 768 步版本。单张本地布局图也可通过 `--layout <PNG路径> --grid 8` 代替 `--manifest`。如需计分，加上 `--truth <答案JSON路径>`。

## 从头做小规模训练

```powershell
& $py -B scripts/train_mini.py --device cpu --output runs/train8
& $py -B scripts/evaluate_system.py --manifest data/demo.json --checkpoint runs/train8/model.pt --static fixed --context sum mlp transformer --output runs/train8_demo
```

默认 8 道训练题 × 6 个 epoch，共 48 次更新。前两轮训练静态匹配，后四轮加入 MLP 和 Transformer 的局部上下文损失。随机初始化，日志为 `train.jsonl`，输出模型为 `model.pt`。改变训练规模可传入自己的 `--manifest`，格式参见 `data/train8.json`，其中每条属于 JigShape train。训练源图与附带的开发、测试源图分开。这是快速复现训练链路的缩小版。历史 91,942 个实例的大规模训练使用不同数据量和调度。

## 输出布局约束

静态求解成功后，系统将行列原点平移至左上角，检查固定朝向、碎片 ID 和网格坐标的一一对应。合法预测保留原布局。若预测重叠、越界或缺块，则根据边缘匹配表估计坐标，用线性分配填满网格，再交替优化棋盘两种颜色的格子。碎片和位置唯一是硬约束。边框和凹凸识别可能出错，修复阶段对不吻合的边计罚，输出中的 `repair_details` 记录冲突数。未成功求解的状态不改写为成功。

运行 `python -B -m unittest discover -s tests` 检查合法性。

## 双向匹配置信度（E2，可选）

在原评测命令后加入 `--reciprocal`，输出的 `accurate` 是原来的合法性修复版（E1），`reciprocal` 是新分支。两者共享静态 CNN 分数和搜索结果。上下文重排如启用，仍单独使用原候选集。默认不开启 E2。

每条边只考虑方向和形状可行的候选。若两端互为唯一第一且两端均有次选，取两端第一、第二名代价差的较小值 d。以全盘正代价差中位数 s 为单位，置信度为 d/(d+s)。单向、平局及无法比较次选的边不加分。匹配代价减去 s 倍置信度，位置估计中的邻接约束权重乘以 1+4 倍置信度。对原布局、已有候选和额外生成的一对一布局求总成本，保留不增加边框及接缝冲突数且成本下降的方案。置信度是相对指标，不能解释为概率。

示例（从项目根目录运行，需支持 CUDA 的 PyTorch 环境）：

```powershell
python -B scripts/evaluate_system.py --manifest data/demo.json --checkpoint weights/chosen.pt --device cuda --static gate --context --reciprocal --output runs/demo_e2
```

CUDA 用于神经网络评分。图像处理、搜索、分配和置信度计算使用 CPU。CPU 环境可将设备改为 `cpu`。本机项目 .venv 为 CPU 版，已验证的 GPU 解释器位于 `../adaptive-jigsaw/.venv/Scripts/python.exe`。

配对评测使用 `scripts/confidence_inputs.py --device cuda` 按上一轮 dev304 的哈希获取相同样本，生成 E1、静态代价及候选缓存。缓存含评测用真值坐标，推理不读坐标。再运行 `scripts/evaluate_confidence.py`，分别比较 E1、等量额外搜索但不加权的对照、E2。输出目录为 `runs/confidence304`，输入缓存可断点续跑。请在相同代码与环境下续跑。

## E3 闭环一致性推理（可选）

在 scripts/evaluate_system.py 的命令中使用 `--cycle`，即可同时输出 E1（accurate）、E2（reciprocal）与 E3（cycle）。只比较静态分支时，传入 `--static gate --context --cycle`。没有该参数时保留原行为。

E3 检查右下、下右两条路径能否通过不同碎片抵达同一终点，使用四条接缝的相对匹配程度给闭环打分。将闭环证据用于生成候选和检查实际布局，优先保留没有增加几何冲突且闭环支持增强、总代价降低的方案。不会读取答案或更新模型。

已有上一节 E2 缓存时，在项目根目录运行 `python -B scripts/evaluate_cycles.py` 复现配对评测。

## E4 局部拆解与重拼（可选）

在 scripts/evaluate_system.py 加入 `--rebuild` 即可依次运行 E1、E2、E3 和 E4。示例使用 CPU，CUDA 环境可指定 `--device cuda`。

```powershell
python -B scripts/evaluate_system.py --manifest data/demo.json --checkpoint weights/chosen.pt --static gate --context --rebuild --output runs/demo_e4
```

E4 根据接缝、边框和局部闭环定位可疑格子，每轮只重排最多 6 块，最多 4 轮。输出 predictions.rebuild.rebuild.moves 中的 cells 使用从零开始的行列坐标，before 和 after 是相同顺序的碎片 ID。没有改善时保留 E3。未传入该选项时不增加重拼开销。

已有 E2 和 E3 缓存时，运行 `python -B scripts/evaluate_rebuild.py` 进行配对实验。

## E5 多步决策 Agent（可选）

在 scripts/evaluate_system.py 的评测命令后加 `--agent` 即可运行 E1 至 E5，默认求解流程不变。例如在项目根目录运行

```powershell
python -B scripts/evaluate_system.py --manifest data/demo.json --checkpoint weights/chosen.pt --static gate --context --agent --output runs/demo_e5
```

E5 从 E4 的合法布局开始，每步重新定位风险位置，在单块交换、三块循环换位、相邻双块整体交换之间选择。最多探索 6 步，每层最多保留 4 个不同的状态。允许临时走向较差的布局，保存符合最终约束的历史最优解。找不到改进时保留 E4。该模块只用 CPU，不训练模型；神经网络评分仍可指定 `--device cuda`。

输出 predictions.agent.pieces 为最终预测。predictions.agent.agent 下的 steps 记录各层候选及最低代价，moves 记录从 E4 到最终解的路径，cells 为从零开始的行列坐标。rolled_back 为真表示最终采用的路径短于搜索深度。已有 E2 和 E4 缓存时，用 `python -B scripts/evaluate_agent.py` 运行 304 题对照实验。

## 官方验证集全量消融

合并 dev304、test96 和 holdout600，共 250 张源图 × 4 种网格。三个清单均来自官方 validation。holdout600 已参与本次评测，后续不再视为未使用的数据。

在有 CUDA 版 PyTorch 的环境中从项目根目录依次运行以下命令。第一步联网获取样本，用冻结权重评分，保存每次搜索在 E1 修复前后的输出与候选。其余步骤可离线运行。

```powershell
python -B scripts/confidence_inputs.py --full-validation --workers 6
python -B scripts/ablate_validation.py
python -B scripts/summarize_ablation.py
python -B scripts/ablation_report.py
```

详见[全量消融报告](reports/2026-12-13/report.md)。脚本会续跑已有目录，更新算法后请先为旧结果另存目录。静态搜索有时间限制，重新生成输入时结果可能略有变化。

## 当时的结果

| 配置 | 开发集整图正确 | 平均位置准确率 |
|---|---:|---:|
| CNN 静态评分，固定权重 | 45/48 | 96.26% |
| 固定权重＋上下文 MLP | 45/48 | 96.26% |
| 固定权重＋局部 Transformer | 45/48 | 96.26% |
| CNN 静态评分，自适应 MLP 门控 | 45/48 | 96.91% |

门控有小幅位置准确率增益，整图正确数相同。Transformer 与直接求和及上下文 MLP 在这轮开发评测中得分相同。各分支共用 CNN，这批结果用于比较上下文和权重融合方式。最终冻结自适应门控版，独立测试只运行了该版。模型构造见 `autojigsaw/network.py`，训练损失见 `autojigsaw/objectives.py`，历史记录见 `reports/final.md`、`reports/pilot.md` 与两份历史汇总 JSON。

Zolver 的依赖源码及 MIT 许可见 `third_party/Zolver`。包内没有原始数据集图像，权重哈希见 `weights/SHA256.json`。
