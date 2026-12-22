from study import out,rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'Arial','font.size':13,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(14,5.6))
for ax,g,title in zip(axes,['all','16'],['All grid sizes','16 × 16 puzzles']):
    data=[r for r in rows(out/'five_summary.csv') if r['grid']==g]
    x=np.arange(len(data))
    for field,label,color,dy in [('fast_pct','First pass','#555C66',-19),('search_pct','With search','#B41231',9)]:
        y=[float(r[field]) for r in data]
        ax.plot(x,y,'o-',lw=2.5,color=color,label=label)
        for i,v in enumerate(y):
            ax.annotate(f'{v:.2f}',(i,v),xytext=(0,dy),textcoords='offset points',ha='center',color=color,fontsize=11)
    ax.set_xticks(x,[r['model'] for r in data])
    ax.set_xlim(-.38,4.38)
    ax.set_title(title+' (n = '+data[0]['n']+')',loc='left',weight='bold',pad=16)
    ax.set_xlabel('Main training progress',labelpad=12)
    ax.margins(y=.30)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Exact reconstruction (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.subplots_adjust(top=.79,bottom=.20,left=.07,right=.98,wspace=.16)
fig.text(.07,.035,'Same cached validation puzzles across checkpoints. The first two checkpoints come from a separate training run.',fontsize=11,color='#555C66')
for ext in ['png','svg']:
    fig.savefig(out/('five_search.'+ext),dpi=180)
