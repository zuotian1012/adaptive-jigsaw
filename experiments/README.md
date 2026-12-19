# AutoJigsaw 实验记录

> 本文记录原实验机上的运行过程，文中的本机路径和进度对应当时的环境。新环境请从[数据准备与半量复核](../half-run.md)开始。已完成的[半量评测](separated/half/report.md)与下方旧权重实验分开统计。

## 半量快照与同题评测

[半量进度](separated/half/status.md)每约 15 秒更新，单独显示距离半量的题数、近半小时速度、预计时刻、原训练进程和三种尺寸的计分进度。主训练共 89,968 题，半数为 44,984。按照现有每 64 题的保存间隔，首个越过半数的检查点为 44,992 题，另含预热 768 次。这里按处理题数定义进度，失败数和实际更新次数单列。

`separated_half.py` 等待目标检查点，先固定 `resume.pt` 文件，再保留对应长度的 `updates.jsonl`，核对训练清单、输入哈希与更新次数。所有快照文件和输出位于 `separated/half/`。`resume.pt` 保留网络和优化器，`model.pt` 用于 CPU 评测。原训练每次用新文件原子替换原检查点，后续更新不会写入固定的副本。两路 CPU 进程使用相同测试清单、评分规则和九种方案。每组满 500 题后在 `scores.md` 公布，全部完成后生成 `report.md` 和 `cases.csv`。半量与全量使用同一批题，对比时需标明训练量和选用依据。

原训练不会自动暂停。进度页显示已开始评测后，手动暂停原训练不会影响半量评测。正常续训仍使用原训练目录的最近检查点。若需从固定的半量状态精确恢复，须在独立的项目副本中将 `half` 里的 `resume.pt`、`updates.jsonl` 和 `settings.json` 配套放入副本的训练目录，保留冻结清单、预热数据和程序版本，避免覆盖更新的全量记录。仅需恢复半量流程时，在项目根目录执行 `D:\ANACONDA\python.exe experiments/separated_half.py`。它会复用已固定的快照和已核验的逐题结果。若在到达半量前关闭该进程，应在训练越过目标前恢复它。后台日志在 `tmp/separated-half.log`、`tmp/half-eval.log` 和对应的 `.err` 中。

## 当前实验 · 固定 Zolver 原题，从头训练

[本轮进度和预计时间](separated/status.md)每 30 秒刷新。[数据核验](separated/verified.json)对照了原版三个清单、1,500 张布局图和答案。官方 `train` 目录中，500 个源图的 4、8、16 三种尺寸用于测试。训练按源 ID 剔除这 500 个源图的全部四种尺寸，包括 12×12。测试清单中的 `split` 仍指物理目录。训练逐题拒绝与测试布局文件哈希相同的输入。部分题目曾用于分析旧方案，本轮保证重新训练时隔离，无法声称全程盲测。

种子 41017，随机初始化。先用训练清单前 128 题预热六轮，再过一遍全部 89,968 题。预热顺序按种子生成，历史预热清单未提供。固定取最终权重，评测前逐条核验训练记录。轮廓模板从预热图中提取。两道题并行，各方法共用同一份网络参数。每题预测写入 `separated/predictions` 后再读答案，采用原版计分并独立复算。每组满 500 题后在 `separated/scores.md` 展示结果。

若中断，在项目根目录确认原任务已退出，运行 `D:\ANACONDA\python.exe experiments/separated_train.py` 从最近检查点恢复，训练结束会自动调用评测。仅恢复评测可用 `AutoJigsaw-mini\.venv\Scripts\python.exe experiments/separated_eval.py`。本轮后台日志为 `tmp/separated-train.log` 和 `.err`。`D:\ANACONDA\python.exe experiments/separated_status.py --follow` 负责刷新进度，在训练明确因下载失败退出时于作业截止前间隔重试。

## 历史实验 · 已停止，以下数据使用旧权重

**评测隔离**　[训练与评测重合核查](results/isolation/audit.md)已按源图 ID 跨尺寸排除官方 train。原版三组共 1,500 题只作复现与开发诊断。[本轮泛化成绩](results/validation.md)只用另留的 [282 道验证题](results/isolation/validation_clean.json)。这批来自官方 validation，已用于本轮评估。后续按结果改进的方法应重新选择未参与开发的评测数据。

**当前主结论**　[另留验证](results/validation.md) 的 16×16 上，门控全搜索与复核加重看拼对相同的 83/94 题。快速拼接为 78/94，复核只重开 13 次全搜索，补回 5 题。13 次均始于不完整布局，仅在未拼满时调用全搜索也能得到 83/94。新方法的位置正确数少 1 块，平均每题从 6.004 秒降至 2.816 秒，约 2.13 倍加速。当前证据支持降低运算开销，尚未证明认知控制器本身提高整图准确率。

另留验证的 4×4、8×8 各从 93/94 提到 94/94，两题来自同一源 ID。固定重建轮廓后再做复核也能取得新方法在所有三个尺寸上的整图成绩，本机平均耗时还更短。后续研究重点是识别布局完整却存在错误的情形。例如 `Unsplash_z2gSHd515EY` 的 16×16 已出现 19 处冲突，两条拼接路径仍给出相同结果，系统过早接受，最终放对 253 块，门控全搜索放对 254 块。应在新的测试来源验证冲突强度和独立证据能否进一步改善整图正确率。

打开 [实时实验记录](results/report.md) 查看各批次的实际分母、同题差异、方法对照和耗时。[轮廓重建消融](results/ablation.md) 比较每题重建和冲突后重看。[严格错题分析](results/ambiguity.md) 单列因碎片像素完全相同而计错的情况。报告每 90 秒更新一次，新的预测在计分完成后纳入。刷新器随所有主批次完成而退出，连续一小时没有新进展则停止并在 `tmp/report.err` 留下记录。中途关机后需要按下文续跑。

[离线纠错演示](results/demo.html) 可在浏览器里切换三种尺寸与三个阶段，照片和预测已嵌入页面。[复核决策分析](results/decisions.md) 用已保存的相同预测比较只补残图、随机分配搜索次数和检查内部冲突。每张图片都来自真实实验，演示特意挑选了自我纠错成功的案例。

额外试验 `pixel.py` 在固定清单的 4×4、8×8 上复查形状相同的碎片，用原像素接缝差异决定是否交换。4×4 检查 5 题，无改动。8×8 检查 51 题，`Unsplash_BnoPHOgbf9M` 从 62 块正确改到 64 块，`Unsplash__Bi4xq6q0SQ` 从 64 块降到 62 块。整图仍为 489/500，未采用此分支。[结果计数](results/pixel/summary8.json)

## 一道题如何触发纠错

在 `Unsplash_7K8x29GnBOU` 的 16×16 验证题上，快速拼接已经填满整张图。水平和垂直的一一匹配检出 6 条冲突。系统尝试从相邻行或列绕行三步，得到另一幅布局，再调用原搜索作对照。绕行假设把第一行第 10 列与第 14 列的 70 号和 63 号碎片对换，接缝总代价从 29161.59 降至 29159.81。事后计分从 254/256 升到 256/256。门控全搜索也拼对了这题。[逐步记录](results/comparison/validation-16-Unsplash_7K8x29GnBOU.json)

在 `Unsplash_CJbjLRV3Le0` 的 4×4 训练题上，初始拼接和绕行均剩两个连通分量，重开搜索也没有满足形状约束的候选。系统重新读取布局图，按同尺寸的轮廓模板重新提取碎片，再沿用相同网络。新布局满足代价下界，事后计分从 0/16 升到 16/16。[单题演示](results/demo-revisit.json)

在项目根目录运行下列命令可直接求解。输入为 JigShape 原版固定方向布局图和尺寸，只输出预测与推理轨迹。末尾路径需选择尚不存在的文件。`complete` 只表示返回完整布局，不能代替正确性判断。

```powershell
$miniPy = '.\AutoJigsaw-mini\.venv\Scripts\python.exe'
& $miniPy experiments/solve.py baseline-local/data/raw/JigShape/train/grid_4x4/Unsplash_CJbjLRV3Le0/layout.png 4 experiments/results/demo-next.json
```

## 如何解释各组数字

- 原版仓库固定 `3756586277d05605e310d12e3f897e44517c9e37`，Zolver 固定 `c1bfa2f3a2cf75a38a1fbc7480d41d518884e658`，应用仓库登记的固定朝向补丁。原版使用 `mask-frame-v1`、`mask-grid-v2`、原始评分、仅平移。Windows 中文目录下在求解子进程中用 OpenCV 内存解码和编码读取及写入相同格式的图。其余算法沿用仓库实现。
- `20261031` 决定抽样，三个尺寸各 500 题，源 ID 一致，同一 ID 的图像内容可能随尺寸改变。开发过的 8 题另算。失败、超时全计零，成功导出的非法布局只给无歧义且位置正确的部分分，整图必须每块身份及坐标都正确。位置按总碎片数计算。整图按全部题数计算。每一组以仓库 `verification.json` 审计和逐题对账为准。
- 三种尺寸的并行题数为 3、2、1，发布值为 4、2、4。提取池固定为 2，限时依次为 60、600、600 秒。16×16 的独立首题预检在本机耗时约 482 秒。预检放在独立目录，不并入正式批次。原版和神经算法前端、预算、搜索均不同，整套系统的差距不能解释成单一模块的因果收益。
- 神经方法共用 `chosen.pt`，权重 SHA-256 前缀为 `de45c8eea869ee60`，本轮只做推理。权重元数据记录 91,942 个实例参与主训练，未附 26 个例外的 ID。固定 500 个源图均属于官方 train，按开发清单报告。历史 `test96` 是 24 个验证源图的四种尺寸，含 12×12，不能与本次 500 题合并。
- 额外验证集先排除 `train8`、`dev48`、`test96` 和 `demo` 的源图。用 `SHA256(20261214:ID)` 排序选前 60 个，三尺寸共 180 题。该组参与方案分析。第二组人工错位另按 `20261214-v2` 选 60 个源图，只做 8×8、16×16。余下 94 个验证源图共 282 题，另留验证，运行前锁定 16×16 整图正确率与门控全搜索的双侧精确 McNemar 检验为主分析。该划分核对了本地可见清单，无法排除其他历史实验曾使用这些图。
- 快速拼接使用门控 CNN 的接缝代价和边界约束。选择性复核检查水平与垂直分配的下界，出现分歧时比较绕行、原搜索等候选。如果感知或搜索仍有冲突，重看版从训练图 `DIV2K_0018` 学取三类轮廓模板，不读其答案。它在每个方向保留规定数量的直边，同时使相向的凸边和凹边总数配平。模板依赖 JigShape 当前布局格式。该控制器基于规则。代价最优和多路径一致都可能出错。
- 固定融合 CNN、求和、MLP 和局部 Transformer 共享候选，候选中没有正确布局时重排无法补救。门控全搜索和复核共享同一感知输出。`compare.py` 先落盘预测，之后才读答案。`reobserve.py` 复用已落盘的初始预测，触发条件只读取预测和轨迹。`confirm.py` 从图片独立运行两条分支，逐题交替先后顺序，全部预测落盘后再计分。
- 人工错位是额外诊断。两版的样本和起点不同，分别与同组逐对交换对照，修复耗时只包括局部操作。`ambiguity.py` 用答案做事后归因，未把相同像素的交换改判为正确。

## 环境和续跑

在根目录运行 `D:\ANACONDA\python.exe experiments/exclude_overlap.py` 可重新核查，另存明细和剔除 500 个源图的从头训练清单。若需过滤其他清单，使用 `--input` 指定一个或多个输入，`--output` 指定新的输出文件。可用 `--exclude` 额外指定曾用于开发的清单。脚本按源图剔除官方训练样本和划分不符的记录，检查已知训练布局哈希，去除重复题。空结果会返回非零退出码。`validation_report.py` 和总报告会独立复查冻结验证清单，出现混入或篡改时停止汇总。

三个环境可并存。`D:\ANACONDA\python.exe` 用于下载、汇总和独立验算。两个项目的 `.venv` 都由 Anaconda 的 Python 3.11.11 创建，依赖分别按 `baseline-local/requirements-win-py311.lock.txt` 和 `AutoJigsaw-mini/requirements.txt` 安装。原版包以可编辑形式安装，mini 采用 PyTorch 2.12.1 CPU 版。原版发布环境的 Python 为 3.11.8。原仓库安装和子模块步骤见 [复现文档](../docs/reproduction.md)。本机环境、数据和子模块补丁已就绪。

当前任务运行时无需执行以下命令。需要断点续跑时，在项目根目录先确认对应进程已经退出。`replay.py` 从 `results/baseline.json` 中的绝对路径找到原版检查点并自动跳过已审计组。切勿对正在运行的同一批次二次启动。原版检查源码快照，神经分支检查权重和程序指纹，改动方法应使用独立实验目录。

```powershell
$basePy = 'D:\ANACONDA\python.exe'
$originPy = '.\baseline-local\.venv\Scripts\python.exe'
$miniPy = '.\AutoJigsaw-mini\.venv\Scripts\python.exe'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'experiments[/\\]' } | Select-Object ProcessId,CommandLine
```

缺少输入时才需要重新准备。JigShape 版本固定为 `636aee0513ce75488f455555d1ad8f595c5c5044`。训练清单检查 PNG 的 SHA-256 和答案的 Git blob 哈希，验证清单保存两种输入的 SHA-256。`repair_v2.py --fetch` 会同时执行第二组人工错位实验。

```powershell
& $basePy experiments/fetch.py
& $basePy experiments/holdout.py
& $miniPy experiments/repair_v2.py --fetch
& $basePy experiments/confirm.py --fetch
```

原版与神经实验可独立执行。以下每行是一个入口，按需在不同终端启动。`reobserve.py` 等待 `compare.py` 的同题输出，`recovery.py` 等待其额外验证结果。`ablate.py` 在 `confirm.py` 生成设置后可开始。`report.py` 与 `ambiguity.py` 不加 `--follow` 时只刷新一次。`check.py` 独立复算当前已有预测并检查分组，主报告在全部神经结果就绪后再次调用它。各批次实际日志放在根目录 `tmp`，原版看 `replay2.log`，错误看对应 `.err`。

```powershell
& $originPy experiments/replay.py
& $miniPy experiments/compare.py
& $miniPy experiments/reobserve.py --follow
& $miniPy experiments/recovery.py
& $miniPy experiments/repair_v2.py
& $miniPy experiments/confirm.py
& $miniPy experiments/ablate.py
& $basePy experiments/check.py
& $basePy experiments/exclude_overlap.py
& $basePy experiments/validation_report.py
& $basePy experiments/demo.py
& $basePy experiments/decisions.py --follow
& $basePy experiments/ambiguity.py --follow
& $basePy experiments/report.py --follow
```
