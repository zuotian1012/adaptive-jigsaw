# 搜索与复查预算实验

在 AutoJigsaw-Pipeline 根目录用 torch-gpu 环境执行。

- python cached_eval.py 读取相邻项目的 replay546/cache，使用 CUDA 重新评分。已有 cached.csv 按模型、源图、尺寸续跑。更换权重或算法时先另存旧表并使用空输出。python cached_summary.py 汇总配对结果，按源图重抽 10,000 次，输出描述性百分位区间。
- python study.py 重做半量历史回放。接收形如 10=目录 的参数，目录中应有 test_final.csv 和 protocol.json。也可以传 10=模型.pt 启动原管线联网评测。训练比例由调用者提供，须另查每个模型的训练清单。不要将旧版模型填入正式比例。
- python budget_check.py 按源图随机对半划分触发样本，重复 100 次。每次用一半估计各网格耗时中位数，另一半回放，timing_splits.csv 记录净增题数。划分之间有重叠。

## 解释限制

缓存实验是 validation 的 546 题中已有特征的 544 题。三组共用相同输入，先用 Gate 初拼，触发时再用原分数搜索。没有原始图，无法重做轮廓观察。pilot、half、chosen 是不同训练快照，不能把差异完全归因于数据量。正式 1500 题结果单列在 scales.csv。

复查回放使用 1500 题里的 275 个触发项和 joint_undo。初拼全部计入基线，追加时间取单次 CPU 完整耗时减初拼耗时，负数截零。超过预算的首题及其后续不计。time.csv 给出额外秒数，不含下载、视觉前端和调度开销。grid_hybrid 按尺寸升序，同尺寸先按收益处理未完成布局，再按冲突数检查完整布局。限定次数用 hybrid。规则经观察数据后提出，需另取新样本验证。
