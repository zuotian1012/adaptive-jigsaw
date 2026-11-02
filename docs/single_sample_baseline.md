# 首张 JigShape 原始 baseline 结果

日期：2026-10-30。样本为训练集 `train/grid_4x4/DIV2K_0001`，不是正式测试集汇总。
协议：`single-sample-v1`，规则在本次求解前写入 [实验协议](experiment_protocol.md)。

## 结果

| 项目 | 结果 |
| --- | --- |
| 程序执行 | 完成，退出码 0 |
| 提取 / 放置 / 唯一 ID | 16 / 16 / 16 |
| 离散布局合法性 | 合法，无缺块、重复 ID 或重复占位 |
| 固定朝向位置准确率 | **87.5%（14/16）** |
| 有向邻接 precision / recall / F1 | **75% / 75% / 75%（36/48）** |
| 整图成功 | **否**，位置型 exact match 为 false |
| 整体旋转对齐补充结果 | 与固定朝向相同，选中 0 度、平移 0 |
| 旋转准确率 | 不可用，样本 JSON 没有显式旋转标签 |
| 原始求解耗时 | 1.348 秒 |
| 从准备后输入到预测导出 | 5.799 秒，含冷缓存导入/提取，排除此前预处理与独立评价 |

这是一次开发样本运行，不能推断整个数据集的准确率或平均速度。

## 可复核产物

主运行目录：`runs/baseline-20261030T110433Z-f39e6013/`。

- 预测布局（本地归档：`../runs/baseline-20261030T110433Z-f39e6013/predictions.json`，未随仓库上传）
- 评价结果（本地归档：`../runs/baseline-20261030T110433Z-f39e6013/metrics.json`，未随仓库上传）
- 原图与重建对照（本地归档：`../runs/baseline-20261030T110433Z-f39e6013/comparison.png`，未随仓库上传）
- ID 网格布局（本地归档：`../runs/baseline-20261030T110433Z-f39e6013/id_layout.png`，未随仓库上传）
- 坐标和旋转转换诊断（本地归档：`../runs/baseline-20261030T110433Z-f39e6013/coordinate_conversion.json`，未随仓库上传）
- `solver.log`、`identity_mapping.json`、`upstream_layout.json`、`environment.json`、`result.json`。
- `independent_audit.json`：独立枚举碎片对，复核 14 个正确位置及 18/24 个方向正确的无向邻接对，等价于 36/48 个有向邻接。
- `source_snapshot/`、`code_manifest.json`、`working_tree.patch`：运行后立即保存的实现/配置/依赖/测试快照及校验值。产物均在 Git 忽略目录中。

## 错误与限制

ID 1 和 11 交换了位置（行列从 0 开始）：

| ID | 预测 `[row,col]` | 真实 `[row,col]` | 预测物理朝向相对输入 |
| --- | --- | --- | --- |
| 1 | [3,1] | [2,0] | 顺时针 270 度 |
| 11 | [2,0] | [3,1] | 顺时针 90 度 |

ID 2、12、13 的位置虽然正确，但原始角点/边提取存在问题：它们的共 12 条边被标为 `UNDEFINED`。求解前后边弦的旋转约为 -26、64、39 度，并非可靠的 90 度倍数，因此预测 `rotation_quarters` 为 null，详细角度保留在诊断文件。

重建图中可见孔洞和错位。**离散布局合法、位置正确率较高，不代表像素重建或朝向正确。** 本次 exact match 明确为 `positions_only`，且仍为失败。没有伪造真值旋转，也没有用标签修正原始边分类或拼接。

## 坐标核验

Zolver 枚举方向未直接作为图像上/右使用。起始碎片的边几何确定本次图轴转换为 `col=-x, row=-y`，随后整体加 `[3,3]`。转换依据输入几何及求解器图结构，不依据真实位置。
求解器给起始碎片重新分配方向枚举却不旋转其像素，因此仅比较初始/最终枚举不能可靠恢复物理朝向；本项目使用相同有向边弦前后夹角。

这属于坐标表示转换；评价阶段没有镜像搜索。补充评价只允许整图旋转和平移，且统一选择一次变换。

## 复现命令

```powershell
# 运行原始求解，终端打印新的运行目录
.\.venv\Scripts\python.exe scripts/run_baseline.py --prepared data/prepared/JigShape/c2eda5dcdbee423c/sample.json --timeout 180

# 独立评价已有运行；新运行时替换 predictions 路径
.\.venv\Scripts\python.exe scripts/evaluate.py --predictions runs/baseline-20261030T110433Z-f39e6013/predictions.json --ground-truth data/raw/JigShape/train/grid_4x4/DIV2K_0001/ground_truth.json

.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`run_baseline.py` 不接受真实标签参数，也不会读取标签或完整原图。`evaluate.py` 单独读取预测和标签，不调用求解器。同一评价重复执行字节一致；不覆盖不同结果。当前入口仅支持一个准备后样本，尚未接入 YAML 批量配置。

## 验证证据

- 29 项 unittest 通过，新增 15 项坐标和评价测试。涵盖正确/交换/缺失/重复/未知 ID、冲突坐标、无邻接、非法字段、平移、旋转、镜像拒绝、旋转标签缺失、失败计零及平局规则。
- 两处评分入口的 `generated_edge_compute`、`real_edge_compute` 函数引用均与原始 Distance 模块相同，已记录为 true。Zolver 子模块仍无源码修改。
- 自带 6 块回归运行 `runs/smoke-20261030T110850Z-35e6acf7/`：与前一工作包的原始布局一致，重建 PNG 字节相同；证据见该目录的 `regression.json`。
- 本次新增的端点快照、ID 映射和坐标转换只读取对象；不更改候选、评分、起始选择或拼接策略。
- 2 秒超时检查生成独立运行 `runs/baseline-20261030T110620Z-944133c7/`：预测状态 timeout，0 块输出，评价主指标计 0、整图失败，进程树已回收且未发现遗留子进程。
- 主运行位置和邻接结果已用另一种枚举方法独立复核，原图和重建图已目视检查。

## 后续工作

单样本闭环完成。下一阶段应先把输入区域/编号识别推广到固定的小批训练样本，运行原始基线并汇总提取失败、边分类异常、求解失败、超时和准确率；冻结正式评测清单后再扩大规模。当前不修改原始 Zolver 的异常行为来提升这张图的得分。
