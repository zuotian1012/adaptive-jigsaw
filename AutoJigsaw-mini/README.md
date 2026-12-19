# AutoJigsaw 最小复现包

这是中期后已完成的固定朝向 CNN 实验。输入为 JigShape 的打乱布局图及网格尺寸，输出为碎片的行列。新设计的多步决策 Agent 仍处于方案阶段。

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

## 当时的结果

| 配置 | 开发集整图正确 | 平均位置准确率 |
|---|---:|---:|
| CNN 静态评分，固定权重 | 45/48 | 96.26% |
| 固定权重＋上下文 MLP | 45/48 | 96.26% |
| 固定权重＋局部 Transformer | 45/48 | 96.26% |
| CNN 静态评分，自适应 MLP 门控 | 45/48 | 96.91% |

门控有小幅位置准确率增益，整图正确数相同。Transformer 与直接求和及上下文 MLP 在这轮开发评测中得分相同。各分支共用 CNN，这批结果用于比较上下文和权重融合方式。最终冻结自适应门控版，独立测试只运行了该版。模型构造见 `autojigsaw/network.py`，训练损失见 `autojigsaw/objectives.py`，历史记录见 `reports/final.md`、`reports/pilot.md` 与两份历史汇总 JSON。

Zolver 的依赖源码及 MIT 许可见 `third_party/Zolver`。包内没有原始数据集图像，权重哈希见 `weights/SHA256.json`。
