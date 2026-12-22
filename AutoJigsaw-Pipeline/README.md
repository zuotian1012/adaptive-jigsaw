# AutoJigsaw | 组内推理与消融管线

固定朝向的 4×4、8×8、16×16 JigShape 拼图。请完整解压到可写目录，保留两个子目录的相对位置。无需访问原作者的电脑或已有项目目录。

- 只看结果可直接打开 [半量结果页](reference/half/results.html)，或阅读[半量实验报告](reference/半量实验报告.md)。
- 半量模型在 final_1217/experiments/separated/half/model.pt，另附决策网络 reference/half/benefit.pt。其他规模的权重另行接入。无需覆盖默认模型。
- 本包用于推理、复查与消融，没有包含训练主干的全套数据和原始图片缓存。仅附一个训练集布局用于离线自测。旋转泛化实验单独管理。

## 1. 安装与离线检查

使用 64 位 Python 3.11，在解压后的 AutoJigsaw-Pipeline 根目录打开 PowerShell。有原工程环境的同学可以先直接运行 python pipeline.py --check。新环境可用以下命令。

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python pipeline.py --check
```

默认使用 CPU。首次调用会编译局部搜索函数。看到 solved_candidate 表示获得了完整候选布局。示例为 JigShape-Train 的 8×8 Unsplash_AXxrS75ViLc，须与主评测分开。

## 2. 接入组员权重

支持与原 JigsawNetwork 同结构、含 network_state 字段的 PyTorch 检查点。请使用组员导出的 model.pt 并保留原文件。下面用 10% 举例，路径按实际情况修改。

```powershell
$w = ".\models\10percent.pt"
& $python pipeline.py --weight $w --check
& $python pipeline.py --weight $w --run --workers 2
```

第二条指令执行离线自测，第三条才开始正式评测。默认测试为 500 张源图 × 3 种网格，共 1500 题。完整评测需联网访问 Hugging Face 的 ShawnLi02/JigShape-Train，使用 verified.json 固定的数据版本。程序分批读取并核验哈希，保留本地特征和预测以便断点续跑。中断后重输原命令。--workers 可选 1 至 5，网络不稳定时选 1。

输出在 reasoning_1220/权重SHA256前16位/，默认半量模型在 reasoning_1220/half/。每份权重独立缓存。请记录权重对应的训练比例、训练来源和随机种子，并核实所有训练阶段排除了评测集的 500 张源图。文件名和训练比例均不会影响评分。

**组内汇总时请提供权重、训练比例、训练清单或划分说明，以及同一输出目录中的 test_final.csv、test_final.json 和 protocol.json。** 不需要发送 obs、pred、undo 目录。

## 3. 固定对照

| 列名 | 方法 |
|---|---|
| fast | 门控 CNN 评分，快速拼接 |
| gate_undo | 保留初始视觉分数，加入环路、束搜索、局部修正和回退 |
| mix_quick | 重新检查轮廓及其像素，快速拼接 |
| mix_undo | 重新观察与搜索结合 |
| joint_undo | 比较多种视觉证据下的候选布局 |

以上方法共用同一触发条件。逐题表中方法列为正确碎片数，全对要求等于 n。每次主评测完成后，根目录会生成 comparison.csv，合并当前机器上已完成的各检查点和 reference 中的历史半量结果。可单独运行 python pipeline.py --collect。比较规模时优先使用同环境重跑的结果，训练比例依据实际记录填写。

## 4. 半量扩展实验与来源

- 默认检查点完整主评测可用 python pipeline.py --run。半量决策网络复训、预算比较和额外分组可用 python pipeline.py --half-extras。额外数据划分仅对原半量模型核验过，勿用于其他规模的独立测试。
- 人工单次交换实验在 --half-extras 生成 panel 特征后，按 [说明](reasoning_1220/intervention/README.md) 运行。已完成的数据在 reference/intervention/。
- reasoning_1220 放置本轮代码，final_1217 内含前端、神经网络、求解库和固定清单。训练模板已导出成 shapes.npz，来源哈希在 origins.json，无需另存训练原图。Zolver 的许可随代码保留。
- 原始半量结果在 reference/，原实验安装的 OpenCV 是 5.0.0。便携包为兼容 NumPy 1.26.4 使用 OpenCV 4.11.0.86。跨平台、库版本及并列分数可能影响少数初拼结果。包内自测不等同于重跑 1500 题。

