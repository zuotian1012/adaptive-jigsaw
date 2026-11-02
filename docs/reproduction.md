# 同伴复现 mask-frame-v1 baseline

本说明复现的是固定朝向、绿色主体框架、原始 Zolver 评分的 baseline，不包含后续固定／自适应权重训练。请记录所用主仓库提交号，双方使用相同提交、数据 revision、清单和设置。当前实现以 Windows 与 CPython 3.11 为验证目标，其他系统尚未完成同等端到端验证。

## 1. 获取代码、固定上游与补丁

在 PowerShell 中依次执行，每一步成功后再继续：

```powershell
git clone --recurse-submodules https://github.com/zuotian1012/adaptive-jigsaw.git
cd adaptive-jigsaw
git rev-parse HEAD
git submodule status
git -C third_party/Zolver apply --check ../patches/fixed-orientation.patch
git -C third_party/Zolver apply ../patches/fixed-orientation.patch
```

上游应为 `c1bfa2f3a2cf75a38a1fbc7480d41d518884e658`。本仓库以“固定子模块提交 + 登记补丁”交付修改，因此补丁应用后子模块显示修改是预期状态；不需要在子模块里另建提交或推送上游。不要对已经应用补丁的工作区再次应用。运行器会检查实际修改是否与登记补丁逐字节一致。

若最初没有递归克隆，先执行 `git submodule update --init --recursive`。请使用自己的新目录，不复制作者的虚拟环境或带绝对路径的运行检查点。

## 2. 安装依赖并运行测试

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-win-py311.lock.txt
.venv/Scripts/python.exe -m pip install --no-deps -e .
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

无需激活虚拟环境，也无需 GPU。锁文件保存作者环境的确切依赖版本；若当前包源无法获得其中某版本，应先解决包源或记录环境差异，不要把更换依赖后的结果称为完全相同环境的复现。

## 3. 先跑 8 张小批

以下下载步骤包含划分索引 `split_index.json`，它是批量运行前验证 train 身份所必需的，不能省略：

```powershell
.venv/Scripts/python.exe scripts/download_jigshape.py --manifest configs/jigshape_sample.json
.venv/Scripts/python.exe scripts/download_jigshape.py --manifest configs/jigshape_train8_frame_v1.json
.venv/Scripts/python.exe scripts/run_batch_baseline.py --manifest configs/jigshape_train8_frame_v1.json --regions-dir configs/jigshape_train8_regions
```

脚本会自动准备白底输入、去编号、匹配身份，再求解和评价；无需手工填写准备后文件的指纹目录。作者这组 8 张开发样本全部位置正确。检查新生成的 `runs/batch-.../summary.json`，确认 `sample_count=8`、`completed=8`、`exact_position_matches=8`；同时查看单张运行的纯平移记录。

这组小批用于确认流程，不属于正式 500 张清单。初始样本／8 张清单还包含原图 `source.png`；正式三组 500 张清单只下载输入 `layout.png` 和独立评价标签 `ground_truth.json`。

## 4. 下载三组固定 500 张数据

```powershell
.venv/Scripts/python.exe scripts/download_jigshape.py --manifest configs/jigshape_train500_grid4_frame_v1.json
.venv/Scripts/python.exe scripts/download_jigshape.py --manifest configs/jigshape_train500_grid8_frame_v1.json
.venv/Scripts/python.exe scripts/download_jigshape.py --manifest configs/jigshape_train500_grid16_frame_v1.json
```

三组使用固定数据 revision `636aee0513ce75488f455555d1ad8f595c5c5044`。正式输入合计约 3.90 GiB（4×4 约 0.20、8×8 约 0.77、16×16 约 2.93 GiB）；处理后输入、重建图、每批源码快照与日志还需额外空间，完整 `runs/` 会明显大于原始输入。

也可以由作者复制 `data/raw/JigShape/` 的对应三组输入、标签与 `split_index.json`。复制后仍运行上述下载命令：它会先校验已有文件，只下载缺失文件；校验失败的已有文件不会被覆盖。仅给编号不能替代图像、标签、固定版本和配置。

`configs/*_regions/`、编号模板和样本清单已随代码提交。**复现时直接使用它们，不运行重新抽样或重新生成清单的工具。** 每种尺寸 500 个 ID 相同不代表图像内容相同；所有失败样本保留，不补抽替换。真实位置只供预测保存后的评价，不输入求解器。

## 5. 运行三组 baseline

```powershell
.venv/Scripts/python.exe scripts/run_frame_baselines.py
```

它先运行并复核 4×4，再并行运行 8×8 与 16×16。预处理自动完成。设置如下：

| 尺寸 | 单张子进程限时 | 批内并发 | 每张提取进程 |
| --- | ---: | ---: | ---: |
| 4×4 | 60 秒 | 4 | 2 |
| 8×8 | 600 秒 | 2 | 2 |
| 16×16 | 600 秒 | 4 | 2 |

统一使用 `no_rotation=True`、`alignment=mask-grid-v2`、`edge_extraction=mask-frame-v1` 和紧凑像素存储。作者的三组批次墙钟分别约 11 分钟、66 分钟、8 小时 47 分钟；机器资源不同会影响耗时，较慢机器可能出现更多超时，不应通过修改限时而不记录来追求同样准确率。内存不足时可按单尺寸串行调度或降低并发，但必须记录差异。

终端首先输出本次 `runs/frame-suite-...` 路径。状态在 `state.json`，三组独立运行路径在其中的 `grids`。各批有 `checkpoint.json`、`progress.json`、最终 `summary.json`、`verification.json`、`per_sample.json` 和图集。成功导出的单样本目录含 `reconstruction.png`、`frame_edge_audit.json`、`translation_audit.json`；几何失败可能只有 `reconstruction_before.png`。

当前套件会把自动生成的本机报告写到 `docs/frame500_baseline.md`，因此该文件在复现后出现本地修改是预期行为。仓库发布用精简证据保存在 `docs/results/mask-frame-v1/`，不会被套件重写。不要将自动报告误当作原发布报告的新版本提交；阅读本次运行结果优先使用对应 `runs/` 中的 JSON。此说明保留既有运行源码，不在发布准备时更改 baseline 行为。

若原协调进程已退出，需要恢复时：

```powershell
.venv/Scripts/python.exe scripts/run_frame_baselines.py --resume runs/frame-suite-实际标识
```

不要对仍运行的任务重复启动，也不要拿另一台机器的历史路径直接续跑。恢复会核对输入、配置、源码和已完成记录；运行期间不要升级依赖或修改源码。失败样本不会因恢复被自动替换或按得分重试。

## 6. 判断复现是否完成

三组都必须有 500 条唯一记录，套件 `status=complete`，每批 `verification.json` 中 `audit_passed=true`。不要只查看成功输出子集。

| 尺寸 | 作者位置正确数 | 作者方向邻接正确数 | 作者整图全对 |
| --- | ---: | ---: | ---: |
| 4×4 | 7365/8000 | 22058/24000 | 450/500 |
| 8×8 | 19411/32000 | 69116/112000 | 268/500 |
| 16×16 | 30558/128000 | 140568/480000 | 90/500 |

这些是对照记录，不是必须凑出的目标。若不同，先对比样本 ID、输入校验值、源码／补丁、依赖、状态分类与超时，再比较同 ID 的预测。原始评分与搜索问题保留，不能为了匹配指标修补错拼或删除失败。框架审计通过也不等于完全消除识别误差。

同伴回传时提供：主仓库提交号、系统／Python／依赖版本、硬件和实际并发、各组 summary／verification／per_sample、新套件 state，以及异常样本的日志；不必上传整个虚拟环境、缓存或全部图像。

## 7. 错配分析与结果发布

错配分析使用同伴自己刚完成的完整运行目录，步骤见 [错配分析报告](mismatch_analysis.md)。它先核验冻结源码，再读日志和预测；12 张补算只用于诊断，不能当作全数据的局部匹配准确率。不要把仓库中的精简结果当作可续跑的完整目录。

作者结果见 [baseline 报告](frame500_baseline.md) 与 [可下载的精简证据](results/mask-frame-v1/README.md)。本次发布的干净检出验证范围另见 [发布验证记录](release_validation.md)。
