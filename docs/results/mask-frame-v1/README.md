# mask-frame-v1 发布结果

本目录为 2026-11-01 完成并复核的三组各 500 张 baseline，以及随后错配分析的精简证据。2026-11-02 从原始本地记录导出，未重新求解、删去失败或改变指标。

- `4x4/`、`8x8/`、`16x16/`：汇总、完整复核结论、精简逐图表、非全对样本表和六张图集。
- `mismatch/`：诊断摘要、精简逐图诊断、12 张抽查清单、局部排序、首次错配分数、形状阈值与策略探针、两张诊断图。
- `provenance.json`：原始来源文件 SHA256 和导出文件 SHA256。该清单不包含本说明自身。
- `suite_state.json`：历史完成状态，所列运行标识用于追溯，不表示完整运行目录包含在仓库中。

精简逐图表删除机器绝对路径和大块内部对象，保留 ID、状态、计数、失败类别与来源运行标识；未去掉任何样本。原始数据、预测、完整日志、缓存、源码快照与逐张重建图仍在原机器的 `data/`、`runs/`。这里的精简文件不能用作原运行的断点续跑检查点。

图集、派生拼图图像及输入配置来源：ShawnLi02 的 [JigShape-Train](https://huggingface.co/datasets/ShawnLi02/JigShape-Train)，固定 revision `636aee0513ce75488f455555d1ad8f595c5c5044`；数据仓库声明为 CC-BY-4.0，原样本 ID 保留在图集和结果中。图集是本项目算法输出或标明的输入展示，不是原图无损重建声明。

求解器来源：[Kawaboongawa/Zolver](https://github.com/Kawaboongawa/Zolver)，MIT，固定提交与修改补丁见 [上游来源记录](../../../third_party/UPSTREAM.json)。

查看 [baseline 报告](../../frame500_baseline.md)、[错配分析](../../mismatch_analysis.md) 或 [复现说明](../../reproduction.md)。
