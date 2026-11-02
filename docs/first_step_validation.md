# 第一工作包验证记录

日期：2026-10-30（Asia/Shanghai）。范围：环境与来源核验、自带示例冒烟、一个真实 4×4 训练样本下载和检查。

## 环境与复现

- Windows 11 专业版，10.0.26200；Intel i5-13600KF，14 核 / 20 逻辑处理器，约 32 GiB 内存。未使用 GPU。
- 项目 `.venv`：Python 3.11.8，NumPy 2.2.6、SciPy 1.14.1、OpenCV 4.10.0、Numba 0.68.1、Matplotlib 3.9.2、PyQt5 5.15.11。
- 原依赖声明 `numba~=0.60` 允许后续 0.x 版本；本次实际解析到 0.68.1。已将全部运行依赖精确版本写入 `requirements-win-py311.lock.txt`。
- `pip install -e .` 与 `pip check` 通过。锁文件只声明本次验证的 Windows / CPython 3.11 组合；其他平台尚未验证。

新环境在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py311.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/smoke_zolver.py --timeout 180
.\.venv\Scripts\python.exe scripts/download_jigshape.py
.\.venv\Scripts\python.exe scripts/inspect_jigshape_sample.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

下载器默认只下载 `configs/jigshape_sample.json` 中的 5 个文件，不下载整个数据集。已有文件先核对大小及 SHA-256 / Git blob SHA-1，不匹配则失败，不覆盖原始数据。相同清单的第二次执行已验证全部复用本地文件。

## Zolver 来源和实际运行

来源：https://github.com/Kawaboongawa/Zolver 。`git ls-remote ... HEAD`、本地 HEAD 和主仓库 gitlink 均为 `c1bfa2f3a2cf75a38a1fbc7480d41d518884e658`。源码工作区保持干净，保留 MIT 许可证及本地 Gitee origin；尚未验证干净递归克隆。

运行目录：`runs/smoke-20261030T103016Z-5964f61f/`。

| 项目 | 结果 |
| --- | --- |
| 输入 | 上游自带 `resources/jigsaw-samples/parpaing6.png` |
| 模式 | `green_screen=False`；原始 generated 评分 |
| 提取 / 放置 | 6 / 6；无重复对象或坐标 |
| 导入 | 1.726 秒 |
| 提取（含 JIT） | 3.612 秒 |
| 求解 | 1.002 秒 |
| 导出 | 0.113 秒 |
| 父进程端到端 | 6.713 秒 |
| 算法正确率 | 未计算，无该样本的机器可读真值 |

日志包含一次 `Strategy.BORDER` 到 `Strategy.FILL` 的原始回退。重建图已目视检查；完成求解不等于所有位置正确。上述时间来自单次冷缓存冒烟，不用于方法性能比较。

产物包含 `solver.log`、`environment.json`、`result.json`、`upstream_layout.json`、`reconstruction.png` 与提取过程图。坐标保留原始 `(x,y)`，边方向保留原始枚举；尚未宣称完成统一行列、旋转契约和永久 ID 映射。

3 秒超时运行：`runs/smoke-20261030T103147Z-ab57020f/`，记录 `status=timeout`，工具内部返回码 124，约 3.134 秒回收进程树。运行后未发现遗留 smoke 或 multiprocessing spawn Python 进程。

异常输入验证：`runs/smoke-20261030T103553Z-cf6622bf/`，不可解码图片被记录为 `status=failed`、`stage=extract`，保留 OpenCV 错误栈，返回码 1；约 0.734 秒退出，未误报为成功。

## JigShape 样本

- 论文：https://arxiv.org/abs/2607.27670
- 数据：https://huggingface.co/datasets/ShawnLi02/JigShape-Train
- 固定 revision：`636aee0513ce75488f455555d1ad8f595c5c5044`。
- 样本：`train/grid_4x4/DIV2K_0001`，三文件合计 1,172,838 字节；另保留数据卡和完整 `split_index.json`。
- 原始数据目录：`data/raw/JigShape/`；下载清单随代码保存，本地下载收据记录每个文件 SHA-256。
- 数据仓库声明 CC BY 4.0；已保留数据卡，样本记录来源为 DIV2K。此记录不代表对所有来源图像权利的独立审核。

实际检查结果：

| 项目 | 结果 |
| --- | --- |
| layout | RGB，724×744，左上背景 `(240,240,240)` |
| source | RGB，512×512 |
| 标签 | `instance_id`、`grid_size`、`n_pieces`、`random_seed`、`source_image`、`dataset`、`piece_size`、`tab_depth`、`tab_width`、`id_to_position`、`edge_signatures` |
| 碎片身份 / 位置 | 16 个 ID；16 个互异且在范围内的目标位置 |
| 边类型标签统计 | 4 个角块、8 个边块、4 个内部块 |
| 数据划分 | 官方索引中仅属于 train |
| 旋转字段 | 样本 JSON 没有显式旋转标签，未伪造零旋转 |

检查报告：`runs/data-inspection-20261030T103254Z-2f35e159/inspection.json`。

已查看 `layout.png`：浅灰背景，编号位于各输入格附近，部分编号紧贴碎片凸起。Zolver 的合成图分支以灰度 254 为阈值，不能直接把该浅灰背景视为白底；下一步需要在输入区域内保护碎片纹理和轮廓，去除文字并建立 ID 映射。不能全图简单删除灰色像素，也不能假定文字和碎片总是独立连通域。

`source.png`、目标位置、边类型标签仅用于检查或后续独立评价，不传给原始求解器。本次没有对 JigShape 样本运行求解，也没有进行预处理、身份映射或准确率评价。

## 行为验证与剩余工作

5 项 unittest 通过：校验与无网络复用、损坏文件拒绝覆盖、Git blob 校验和大小检查、路径逃逸拒绝、JSON 重复键检测，以及合法/冲突/越界/缺失位置检查（部分情形在同一测试方法中）。

第一工作包完成不代表 P0–P3 全部验收。后续仍需：配置语义校验、干净克隆验证、输入预处理与永久 ID 映射、统一坐标与朝向、独立评价器、批量执行与正式实验协议。
