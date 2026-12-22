from audit_final import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
p.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
a=read('audit').query("grid=='all'")
models=list(a.model.unique())
def graph(study,methods,labels,y,title,name):
 b=a[a.study==study]
 fig,ax=p.subplots(figsize=(10,5.2))
 for m,color in zip(models,['#d9623c','#df9e20','#219891','#3474bd','#26385a']):
  t=b[b.model==m].set_index('method').loc[methods]
  ax.plot(labels,t[y],marker='o',lw=2,label=m,color=color)
 ax.set_ylabel('整图正确率 (%)' if y=='em' else '平均每题额外耗时 (ms)')
 ax.set_title(title,loc='left',pad=16,weight='bold',fontsize=16)
 ax.legend(ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.1))
 ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(D/(name+'.png'),dpi=220);p.close(fig)
methods=['fast','hit1','hit4','hit8','hit16','hit32','hit64','hit128']
labels=['快速','1','4','8','16','32','64','128']
graph('widths',methods,labels,'em','只改变束宽时，五档模型的整图正确率如何变化？','width_accuracy')
graph('widths',methods,labels,'mean_extra_ms','搜索成本随束宽变化，未触发搜索的题目计为零','width_cost')
graph('ladder',['fast','loop','beam','repair','undo'],['快速','+ 环路','+ 双向束搜索','+ 交换修复','+ 回溯'],'em','逐步加入推理模块，比较同一批 544 道拼图','ladder_accuracy')
b=read('paired_fix_summary').query("grid=='all'")
fig,axes=p.subplots(1,2,figsize=(11,5),sharey=True)
for ax,pat,title in zip(axes,['uniform','cluster'],['随机交换','集中交换']):
 for m,label,color in zip(['side_average','four','agree','positive'],['单侧平均','四邻域','最优交换一致','双方均支持'],['#8997aa','#3474bd','#d9623c','#219891']):
  t=b[(b.method==m)&((b.pattern==pat)|(b.pairs==0))].sort_values('pairs')
  ax.plot(t.pairs.astype(str),t.final,marker='o',lw=2,color=color,label=label)
 ax.set_xlabel('注入交换对数');ax.set_title(title);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('最终整图正确率 (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(D/'correction.png',dpi=220)
d=read('stable')
d['delta']=(d.undo==d.grid**2).astype(int)-(d.fast==d.grid**2).astype(int)
b=d.pivot(index=['source','grid'],columns='model',values='delta').reset_index()
rows=[]
for m in models[:-1]:
 delta=b[m]-b['100%']
 lo,hi=ci(b,delta)
 rows.append(dict(model=m,relative_to='100%',extra_gain_pp=100*delta.mean(),lo=lo,hi=hi))
save('interaction_ci',rows)


