"""Generate Markdown tables from validated summary and paired differences."""
import csv
from pathlib import Path

base = Path(__file__).resolve().parents[1]/"runs/ablation1000"


def load(name):
    with (base/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def report():
    summaries = load("summary.csv")
    contrasts = load("contrasts.csv")
    rows = load("paired.csv")
    lines = [
        "# JigShape 官方验证集全量消融",
        "",
        "250 张源图，每张生成 4×4、8×8、12×12 和 16×16 四局，共 1,000 局、120,000 块。"
        "按 dev304、test96、holdout600 的顺序合并。test96 也来自官方验证集。最后 600 局为首次评测，此后已不再是盲测集。",
        "",
        "使用冻结的 chosen.pt，无训练。Fixed 和 Gate 分别使用固定融合和自适应融合。"
        "每个分支每局只运行一次基础搜索，保存修复前后布局、候选和边代价，所有消融共享这些输入。"
        "CNN 在 GPU 上评分，拼图搜索在 CPU 上运行。原始搜索有时间预算，重新生成输入可能有波动。",
        "",
        "0 表示本项目 CNN 的原始搜索，1 为布局合法性修复，2 为双向置信度，3 为闭环一致性，4 为局部重拼，5 为多步规划。"
        "数字按执行顺序列出开启的模块。后续算法要求完整排列，因此以 1 为共同起点，遍历 2 至 5 的 16 种组合。"
        "control 在 1 后额外搜索一次，采用与 12 相同的投影流程，关闭双向置信度奖励。",
        "",
        "移除 2 时也关闭后续双向置信度加权和基于互选的候选推荐，保留尺度归一化和基础接缝拟合度。"
        "移除 3 时也移除后续闭环风险、能量奖励和闭环增益门槛。保留各分支原有搜索预算。",
        "",
        "EM 为整图位置全对的局数。PA 为每局位置正确率的算术平均，AA 为每局相邻关系正确率的算术平均。"
        "固定朝向，仅归一化平移。无输出按三个指标均为零计入分母，非法布局不计 EM，PA 和 AA 沿用项目逐块与逐边规则。"
        "正确块数直接求和，大网格权重较高，可能与 PA 排名不同。",
    ]
    for subset,title in [("all","全部验证集"),("holdout600","首次评测的 600 局")]:
        lines += ["",f"## {title}","","| 分支 | 配置 | EM | PA | AA | 正确块数 | 非法输出 | 无输出 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in summaries:
            if r["subset"]!=subset or r["grid"]!="all":
                continue
            lines.append(f"| {r['method']} | {r['arm']} | {r['em']}/{r['n']} | {float(r['pa']):.4%} | "
                         f"{float(r['aa']):.4%} | {r['correct']} | {r['invalid']} | {r['failed']} |")
        lines += ["","### 配对变化","",
                  "箭头表示从左到右的变化。增减局数分别统计改善与退步。PA 差值和区间单位均为百分点。"
                  "以源图为单位有放回抽样 10,000 次，每次保留同图的四个网格，随机种子 41017。"
                  "95% 百分位区间未做多重比较校正，少数变化样本的区间需谨慎解读。",
                  "","| 分支 | 配置变化 | EM 增/减 | PA 增/减 | PA 差 | 95% 区间 | 正确块变化 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in contrasts:
            if r["subset"]!=subset:
                continue
            lines.append(f"| {r['method']} | {r['before']} → {r['after']} | {r['em_wins']}/{r['em_losses']} | "
                         f"{r['pa_wins']}/{r['pa_losses']} | {float(r['pa_pp']):+.4f} | "
                         f"[{float(r['pa_low']):+.4f}, {float(r['pa_high']):+.4f}] | {int(r['correct_gain']):+d} |")
    lines += ["","## 不同网格下的全量结果","","| 分支 | 网格 | 配置 | EM | PA | AA |","|---|---:|---|---:|---:|---:|"]
    for r in summaries:
        if r["subset"]=="all" and r["grid"]!="all" and r["arm"] in ("0","1","12345"):
            lines.append(f"| {r['method']} | {r['grid']} | {r['arm']} | {r['em']}/{r['n']} | "
                         f"{float(r['pa']):.4%} | {float(r['aa']):.4%} |")
    lines += ["","## 无输出记录",""]
    for r in rows:
        if r["arm"]=="0" and r["status"]!="ok":
            lines.append(f"- {r['method']} · {r['source']} · {r['grid']}×{r['grid']} · {r['status']}")
    lines += ["","[实验设置](settings.json) · [样本清单](manifest.json) · [汇总](summary.csv) · "
              "[配对变化](contrasts.csv) · [逐局指标](paired.csv) · [复现说明](../../README.md)"]
    (base/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
