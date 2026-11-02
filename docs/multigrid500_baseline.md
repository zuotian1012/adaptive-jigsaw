# 500 张 8×8 与 500 张 16×16 训练基线

历史实验状态：8×8 已完成 500 张并全量复核，位置 11511/32000（35.97%）、邻接 40506/112000（36.17%）、整图 59/500。旧 16×16 按新的框架修改任务停止，85 条完成记录及未完成尝试保留；原汇总流程已停止。新的三尺寸实验见 [绿色框架报告](frame500_baseline.md)。

两组复用固定的 500 个训练 ID，全部输入文件及可见编号已经核验，运行前 55 项测试通过。保持原始评分、固定输入朝向，仅允许平移；使用 `mask-grid-v2` 和紧凑像素存储。失败和超时保留在分母内，不处理提取像素损失。详细规则见 [实验协议](experiment_protocol.md)。

| 尺寸 | 运行目录 | 当前进度 | 检查点 |
| --- | --- | --- | --- |
| 8×8 | `runs/large-baseline-20261031T104203Z-a78de722` | 实时记录（本地归档：`../runs/large-baseline-20261031T104203Z-a78de722/progress.json`，未随仓库上传） | 检查点（本地归档：`../runs/large-baseline-20261031T104203Z-a78de722/checkpoint.json`，未随仓库上传） |
| 16×16 | `runs/large-baseline-20261031T104205Z-b6f69541` | 实时记录（本地归档：`../runs/large-baseline-20261031T104205Z-b6f69541/progress.json`，未随仓库上传） | 检查点（本地归档：`../runs/large-baseline-20261031T104205Z-b6f69541/checkpoint.json`，未随仓库上传） |

局部汇总仅统计已完成记录，不代表全部 500 张的最终准确率。相同 ID 在官方不同尺寸目录中可能对应不同图像内容，因此不能作为同原图的尺寸因果对照。旧 4×4 的几何规则、超时和并行设置也不同。

每张限时 600 秒，提取池 2 进程；8×8 批内 2 张并行，16×16 批内 4 张并行。结果逐张保存，配套汇总流程会在完成后检查输入、代码、产物校验和、零旋转、纯平移与原始评分引用，重新评价全部预测，生成逐张结果、失败原因和重建图合集。

汇总流程状态（本地归档：`../runs/multigrid500-completion-20261031.json`，未随仓库上传）。只有状态为 `complete` 且报告列出两组各 500 条复核通过时，才代表本轮全部完成。

本机执行命令（已有协调器运行时不要重复启动）：

```powershell
.venv/Scripts/python.exe scripts/run_large_baseline.py --manifest configs/jigshape_train500_grid8_seed20261031.json --regions-dir configs/jigshape_train500_grid8_seed20261031_regions --workers 2
.venv/Scripts/python.exe scripts/run_large_baseline.py --manifest configs/jigshape_train500_grid16_seed20261031.json --regions-dir configs/jigshape_train500_grid16_seed20261031_regions --workers 4
```

协调器异常中断后，在对应命令追加 `--resume` 及上表运行目录。续跑核对代码、配置、输入和已完成产物，保留完成的失败样本。
