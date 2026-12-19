# 固定朝向 AutoJigsaw 实验结果

在全部 91,968 个官方训练实例的处理结果对账后，按完整开发集选择了 `gate/accurate`。实际参与主训练的实例为 91,942 张，已核验输入失败为 24 张，用户明确排除 2 张。

## 封存测试

共 96 张拼图，整图正确 **95 张**，平均位置准确率 **99.92%**，执行失败 0 张。
模型 SHA-256 前缀 `de45c8eea869ee60`。分尺寸结果及逐图预测见 `runs/frozen/test`。

## 开发集消融

| 检查点 | 方法 | 整图正确 | PA |
|---|---|---:|---:|
| de45c8eea869 | fixed/accurate | 45/48 | 96.26% |
| de45c8eea869 | fixed/sum | 45/48 | 96.26% |
| de45c8eea869 | fixed/mlp | 45/48 | 96.26% |
| de45c8eea869 | fixed/transformer | 45/48 | 96.26% |
| de45c8eea869 | gate/accurate | 45/48 | 96.91% |
| 67c2946b9cfb | fixed/accurate | 45/48 | 96.39% |
| 67c2946b9cfb | fixed/sum | 45/48 | 96.39% |
| 67c2946b9cfb | fixed/mlp | 45/48 | 96.39% |
| 67c2946b9cfb | fixed/transformer | 45/48 | 96.39% |
| 67c2946b9cfb | gate/accurate | 45/48 | 96.78% |

本轮只判断固定朝向拼装表现。旋转增强与拼图直觉实验尚未实施。
