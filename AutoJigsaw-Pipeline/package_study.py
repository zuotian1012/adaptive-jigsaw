from study import *
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(10,5.6))
a=rows(out/'cross_summary.csv')
for m,label,c,mark in [('fast','First pass','#555566','o'),('strip','Cached contours','#c38137','s'),('search','Search','#a71930','o'),('strip_search','Cached contours + search','#245080','s')]:
    b=[r for r in a if r['method']==m]
    ax.plot([r['model'] for r in b],[float(r['EM']) for r in b],marker=mark,color=c,label=label,lw=2)
ax.set(xlabel='Main training progress',ylabel='Exact reconstruction (%)',ylim=(81,97))
ax.grid(axis='y',alpha=.2)
ax.legend(loc='lower right')
ax.set_title('Search across five checkpoints on 544 validation puzzles',weight='bold')
fig.tight_layout()
fig.savefig(out/'interaction.png',dpi=190)
with zipfile.ZipFile(root/'AutoJigsaw_E1-E6.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in 'cross.py rotation.py finish_study.py study.py review_policy.py trace_case.py make_demo.py package_study.py'.split():z.write(root/n,n)
    for n in 'five.csv cross.csv cross_summary.csv rotation.csv rotation_summary.csv transfer.csv trace.json backtrack.html time.csv test_quota.csv interaction.png experiments.md'.split():z.write(out/n,'study/'+n)
    for n in ['reference/half/test_final.csv','reference/intervention/trials.csv','weights/separated/manifest.json']:z.write(root/n,n)
