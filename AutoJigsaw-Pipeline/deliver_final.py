from audit_final import *
import zipfile,hashlib
a=read('audit').query("grid=='all'")
m=list(a.model.unique())
def table(d):
 h='| '+' | '.join(d.columns)+' |\n|'+'---|'*len(d.columns)+'\n'
 return h+'\n'.join('| '+' | '.join(map(str,x))+' |' for x in d.round(2).values.tolist())
def grid(name,field='exact'):
 b=a[a.study==name]
 return table(b.pivot(index='model',columns='method',values=field).loc[m,b.method.unique()].reset_index())
q=read('quota_new')
q=q[q.quota==30].pivot(index='model',columns='method',values='exact').loc[m].reset_index()
report=f"""# 从视觉直觉到认知推理 · 期末实验核验

五个训练进度检查点，网络容量相同。1% 和 10% 来自重跑，训练样本和优化步数一起变化。验证集为 182 个来源、544 题，4/8/16 阶各 182/181/181 题。整图要求全部位置正确，未生成合法结果记失败。以下表默认是拼对的整图张数。用同一来源作为重采样单位，配对 bootstrap 5000 次。区间反映样本波动，未覆盖多次独立训练。

## E2 / E3　主结果

{grid('ladder')}

快速拼接后只对触发复查的题依次加入环路一致性、两个起点的 32 宽束搜索、同型交换、深度优先回溯。每步保留候选并按代价选择。下表为相对快速拼接的净变化，gain、lo、hi 单位为百分点。saved 和 lost 是救回与改坏的张数。

{table(a[(a.study=='ladder')&(a.method=='undo')][['model','em','saved','lost','gain','lo','hi','mean_extra_ms']])}

相对全量检查点的额外推理收益及 95% 区间

{table(read('interaction_ci'))}

## 单独改变束宽

{grid('widths')}

平均每题额外毫秒，未触发搜索计零，不含图像处理与初始打分。并行实验期间的墙钟时间只用于粗略比较。32 宽重复三次比对逐题正确块数。此处只加束搜索，没有环路候选、交换或回溯。

{grid('widths','mean_extra_ms')}

## E1　架构

{grid('architecture')}

颜色、CNN 和固定融合沿用相同几何约束。固定融合产生初始布局及至多 12 个同型交换候选，求和、MLP、Transformer 分别重排。三者逐题正确块数一致。Gate 为独立快速打分。架构轮采用常规 GPU 计算，主结果使用确定性复跑，跨轮不作一两题的优劣推断。

## E4　多错误干预

{table(read('paired_fix_summary').query("grid=='all' and pairs in [0,8]")[['pattern','pairs','method','once','step8','final','worse']])}

上表为百分比。8、16 阶共 362 题，Unsplash_b7rnUVRvWtU 的 8 阶边型与答案不一致，排除后 361 题。由标准答案生成 0、1、2、4、8 对不重叠同型交换。集中组优先靠近随机中心。纠错只看当前棋盘和边代价，最多 16 步，记录同一轨迹第 1、8 步与终点。单侧取四个方向的平均。four 使用四邻域，agree 要求网络与条带最优交换完全相同，positive 只要求条带也支持网络提议。worse 是最终正确块数低于初始值的比例。合成错误的恢复率不能外推成自然失败的恢复率。

## E5　固定复查 30 题

{table(q)}

冻结半量模型的路由器，复查动作为完整门控搜索。随机列是均匀抽样期望。规则优先未拼完再按冲突排序，混合策略对未拼完题按收益排序。相同复查次数不保证耗时相等，详见 quota_new.csv。历史原图动作与本次动作不同。

## E6　旋转

{table(read('turn_summary').query("grid=='all'")[['mode','base','exact','em','pa','saved','lost']])}

正向对照 512/544。每片独立模拟四种直角旋转，允许整图统一旋转，位置和方向必须同时正确。blind 固定方向，search 枚举方向，aug 双向平均，control 和 rotated 在 aug 上加权 0.05 引入小型边缘分类器。8 个独立训练拼图，正负比 1 比 4，同初始化同训练 180 步，仅后者随机转动各片的边索引。主干冻结，没有对原图重分割或全模型微调。验证数据不参与训练。单个旋转种子。

## 数据与复现

在 AutoJigsaw-Pipeline 根目录解压。torch-gpu 环境依次执行 stable.py、stable_width.py、architecture.py、paired_fix.py、rotation.py、train_turn.py。历史对照由 cross.py、widths.py、ladder.py、multi.py、longfix.py 生成。带断点续跑的脚本会跳过已有行，重跑可使用项目副本和空 study 目录。依赖原项目五档权重、reference 路由器、相邻旧项目 replay546 与 verifier 缓存。用装有 pandas、numpy、matplotlib 的 Python 执行 audit_final.py、charts_final.py、deliver_final.py。压缩包为项目增量，不包含原数据与五档权重。

主分析使用 stable、stable_width 和 paired_fix。两条独立管线逐题核对快速正确块数与触发决定。常规计算的旧结果保留在 cross 等文件，差异见 repeat_check。未确认具体数值波动来源。历史 1500 题原图结果和 Zolver 不进入本轮同题排名。当前缺少整批原图，条带复查只代表缓存边缘证据，无法据此宣称已复现五档原图重观察。
"""
(D/'期末实验核验.md').write_text(report,encoding='utf-8-sig')
files=[D/'期末实验核验.md']+[D/(n+'.csv') for n in 'stable stable_width paired_fix paired_fix_summary ladder widths multi multi_summary longfix longfix_summary architecture cross rotation turn turn_summary audit quota_new repeat_check interaction_ci'.split()]
files+=[D/(n+'.png') for n in 'width_accuracy width_cost ladder_accuracy correction'.split()]+[D/f'turn{i}.pt' for i in range(2)]
files+=[D.parent/(n+'.py') for n in 'cross rotation widths ladder architecture multi longfix train_turn deterministic stable stable_width paired_fix audit_final charts_final deliver_final'.split()]
dest=D.parent/'AutoJigsaw-Final-Audit.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.relative_to(D.parent))
 z.writestr('audit_sha256.txt','\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(D.parent).as_posix() for f in files))
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print(len(files),dest.stat().st_size)
