# AutoJigsaw 半量实验工作说明

本实验研究固定朝向拼图中的自我纠错。系统先凭局部接缝快速拼图，再检查整体布局是否自洽，遇到矛盾时重新搜索或观察碎片轮廓。

**交接入口**　[半量进度](experiments/separated/half/status.md) · [九种方案成绩](experiments/separated/half/scores.md) · [Zolver 对比与错误分析](experiments/separated/half/report.md) · [逐题明细](experiments/separated/half/cases.csv)

## 数据与评测

训练从随机权重开始，预热 768 次。半量快照取主训练处理完 **44,992 题**后的检查点，覆盖 11,248 个源图，4×4、8×8、12×12、16×16 各 11,248 题。输入提取失败的题会单独记录，不更新权重。

测试沿用 Zolver 的 500 个源图，4×4、8×8、16×16 各 500 题，共 **1,500 题**。训练时排除这些源图的所有尺寸。位置准确率按放对的碎片数计算，整图正确率要求每块身份和位置都正确。失败题保留在分母中。

## 方法与性能

- **已有方法**　CNN 提取边缘特征，与颜色、形状线索融合。门控网络按边调整三种线索的权重。另用求和、MLP 和 Transformer 比较候选布局。
- **本轮改进**　快速拼接形成初判。复核模块用水平和垂直方向的一一匹配发现冲突，再沿相邻行列绕行验证。判断仍不一致时启动深度搜索，找不到合法布局时重新提取轮廓。

| 尺寸 | Zolver 位置准确率 | Zolver 整图正确率 |
|---|---:|---:|
| 4×4 | 92.06% | 90.00%（450/500） |
| 8×8 | 60.66% | 53.60%（268/500） |
| 16×16 | 23.87% | 18.00%（90/500） |

半量快照的准确率和相对 Zolver 的提升见[同题分析报告](experiments/separated/half/report.md)。此前用另一份权重在 94 道 16×16 验证题上，门控搜索与复核加重看均拼对 83 题，后者平均耗时从 6.00 秒降至 2.82 秒。该结果支持按需复核能节省计算，尚未证明它能提高整图正确率。

**认知推理分析**重点看两类案例。一类是初判已经填满但位置有误，复核发现冲突并纠正。另一类是两条推理路径依赖相同的接缝证据，一致接受了错误布局。对照快速拼接、复核和重看三个阶段的错转对与对转错次数，可以判断系统何时值得重新思考。

## 核心文件

| 文件 | 用途 |
|---|---|
| [network.py](AutoJigsaw-mini/autojigsaw/network.py) · [objectives.py](AutoJigsaw-mini/autojigsaw/objectives.py) | 定义共享 CNN、门控与上下文评分网络，以及训练损失。 |
| [separated_data.py](experiments/separated_data.py) · [separated_train.py](experiments/separated_train.py) | 核验训练与测试隔离，读取训练题，更新权重并保存检查点。 |
| [separated_half.py](experiments/separated_half.py) | 固定半量检查点，刷新进度页，启动评测和报告汇总。 |
| [compare.py](experiments/compare.py) · [separated_eval.py](experiments/separated_eval.py) | 在同一批题上运行各方案，先保存预测，再读取答案计分并复核。 |
| [reason.py](experiments/reason.py) · [reobserve.py](experiments/reobserve.py) | 实现冲突检测、绕行验证、选择性搜索和轮廓重看。 |
| [separated_report.py](experiments/separated_report.py) | 逐题匹配 Zolver 发布记录，统计性能差异、错误类型和纠错案例。 |
| [half/](experiments/separated/half/) | `model.pt` 用于评测。`resume.pt` 保留优化器和训练位置，配合 `updates.jsonl`、`settings.json` 可续训。`predictions/` 保存逐题布局与推理轨迹。 |

## 获取数据与复核结果

阅读论文、成绩和逐题预测无需下载原始数据。下列步骤用于在独立副本中准备输入并根据已存预测重新生成半量报告。程序会写入报告和 CSV。训练、完整推理与旧实验的环境见[实验记录](experiments/README.md)。

在项目根目录打开 Windows PowerShell，使用 Python 3.11。脚本按相对路径读取独立的基线目录 `baseline-local`。下面固定原始提交，并保留当时 Windows 版评分脚本的 CRLF 换行。

```powershell
git -c core.autocrlf=true clone --no-checkout https://github.com/zuotian1012/adaptive-jigsaw.git baseline-local
git -C baseline-local -c core.autocrlf=true checkout --detach 3756586277d05605e310d12e3f897e44517c9e37
py -3.11 -m venv AutoJigsaw-mini/.venv
$py = (Resolve-Path AutoJigsaw-mini/.venv/Scripts/python.exe).Path
& $py -m pip install -r AutoJigsaw-mini/requirements.txt
& $py experiments/fetch.py
& $py experiments/separated_data.py
Push-Location experiments
& $py -c "from separated_report import report, ROOT; report(ROOT / 'half')"
Pop-Location
```

`fetch.py` 根据基线清单从 Hugging Face 获取划分索引、布局图及答案。下载量较大。`separated_data.py` 检查测试输入并重新缓存预热样本。运行原版 Zolver 还需按[基线复现说明](docs/reproduction.md)在 `baseline-local` 内准备子模块、补丁与独立环境。

本仓库保留半量快照和主训练暂停时的进度。主训练后来处理到 48,896 题，尚未完成全量评测。半量结果一律以 [half 目录](experiments/separated/half/) 为准。原始图片、虚拟环境、临时缓存、锁文件及含本机路径的运行状态未随仓库发布。
