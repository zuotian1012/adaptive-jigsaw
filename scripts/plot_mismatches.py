"""Generate diagnostic figures from saved analysis, without editing input images."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from adaptive_jigsaw.evaluation.mismatch import ROOT,read


def plot(out):
    summary=read(out/'summary.json')['population']
    fig,ax=plt.subplots(figsize=(10,4.4))
    categories=[('exact','Exact','#39855b'),('legal_wrong','Valid but wrong','#e8b64b'),
                ('invalid_output','Out of grid','#e47b42'),('geometry_failed','Duplicate placement','#b9404c'),
                ('input','Input/extraction failure','#a9b1bb'),('timeout','Timeout','#654c93')]
    left=np.zeros(3)
    for key,label,color in categories:
        values=[]
        for g in ('4','8','16'):
            c=summary[g]['categories']
            values.append(c.get(key,0) if key!='input' else c.get('preprocess_failed',0)+c.get('extraction_failed',0))
        ax.barh(range(3),values,left=left,label=label,color=color)
        for i,v in enumerate(values):
            if v>=11:ax.text(left[i]+v/2,i,str(v),ha='center',va='center',color='white' if key in ('exact','geometry_failed') else '#202020',fontsize=10)
        left+=values
    ax.set(yticks=range(3),yticklabels=['4 x 4','8 x 8','16 x 16'],xlim=(0,500),xlabel='Puzzles (all 500 retained per size)',title='Fixed-orientation mask-frame-v1: where runs ended')
    ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=3,frameon=False)
    fig.tight_layout();fig.savefig(out/'failure_breakdown.png',dpi=160,bbox_inches='tight');plt.close(fig)

    selection=[s for s in read(out/'probe_selection.json')['samples'] if s['category']=='legal_wrong' and s['grid'] in (8,16)]
    fig,axes=plt.subplots(2,2,figsize=(12,12))
    for row,s in enumerate(selection):
        g=s['grid'];truth=read(ROOT/'data/raw/JigShape'/s['puzzle_id']/'ground_truth.json')['id_to_position']
        prediction=read(Path(s['baseline_run'])/'predictions.json')['pieces']
        pred={p['piece_id']:[p['row'],p['col']] for p in prediction}
        wrong=sum(truth[k]!=v for k,v in pred.items())
        for col,(title,positions) in enumerate([('Target positions',truth),('Baseline positions',pred)]):
            ax=axes[row,col];color=np.zeros((g,g))
            if col:
                for sid,(r,c) in positions.items():color[r,c]=2 if truth[sid]!=[r,c] else 1
            ax.imshow(color,cmap=ListedColormap(['#e9edf2','#d5eddf','#ef9c9c']),vmin=0,vmax=2)
            for sid,(r,c) in positions.items():ax.text(c,r,sid,ha='center',va='center',fontsize=8 if g==8 else 5)
            ax.set_xticks(np.arange(-.5,g,1),minor=True);ax.set_yticks(np.arange(-.5,g,1),minor=True)
            ax.grid(which='minor',color='white',linewidth=.6);ax.tick_params(which='both',bottom=False,left=False,labelbottom=False,labelleft=False)
            ax.set_title(f'{g} x {g} | {s["sample_id"]}\n{title}'+(f' | {wrong} misplaced' if col else ''),fontsize=10)
    fig.suptitle('Legal-layout mistakes: IDs show swaps; red = wrong position, green = correct',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/'legal_mismatch_maps.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('analysis_dir',type=Path)
    plot(parser.parse_args().analysis_dir.resolve())
