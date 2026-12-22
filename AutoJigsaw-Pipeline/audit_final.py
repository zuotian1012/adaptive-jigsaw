from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent/'study'
read=lambda n:pd.read_csv(D/(n+'.csv'))
def save(n,b):pd.DataFrame(b).round(5).to_csv(D/(n+'.csv'),index=False)
key=['model','source','grid']
def unique(s):
 d=read(s)
 assert len(d)==2720 and not d.duplicated(key).any(),(s,len(d))
 return d.set_index(key).sort_index()
def ci(d,delta):
 g=pd.DataFrame(dict(v=np.asarray(delta),s=d.source.to_numpy())).groupby('s').v.agg(['sum','size']).to_numpy()
 r=np.random.default_rng(1221).integers(len(g),size=(5000,len(g)))
 b=g[r].sum(1)
 return np.percentile(100*b[:,0]/b[:,1],[2.5,97.5])
def compare(d,col,base):
 y=(d[col]==d.grid**2).astype(int);z=(d[base]==d.grid**2).astype(int)
 lo,hi=ci(d,y-z)
 return dict(n=len(d),exact=y.sum(),em=100*y.mean(),pa=100*(d[col]/d.grid**2).mean(),saved=sum(y>z),lost=sum(y<z),gain=100*(y-z).mean(),lo=lo,hi=hi)
def multi(name='multi',methods=6):
 d=read(name)
 assert len(d)==361*9*methods and not d.duplicated(['source','grid','pairs','pattern','method']).any()
 assert ((d.grid**2-d.before)==d.pairs*2).all()
 d.loc[d.method.isin(list('NESW')),'method']='side_average'
 if 'step8' not in d:d['step8']=d.final
 d['once_ok']=d.once==d.grid**2;d['final_ok']=d.final==d.grid**2
 d['pa']=d.final/d.grid**2;d['worse']=d.final<d.before
 rows=[]
 for grid,t in [('all',d),('8',d[d.grid==8]),('16',d[d.grid==16])]:
  for (p,q,m),x in t.groupby(['pattern','pairs','method']):
   rows.append(dict(grid=grid,pattern=p,pairs=q,method=m,n=len(x),once=100*x.once_ok.mean(),step8=100*(x.step8==x.grid**2).mean(),final=100*x.final_ok.mean(),pa=100*x.pa.mean(),worse=100*x.worse.mean(),edits=x.edits.mean()))
 save(name+'_summary',rows)
def rotation():
 d=pd.concat([read('rotation'),read('turn')])
 b=d.pivot(index=['source','grid'],columns='mode',values='joint').reset_index()
 assert len(b)==544 and b.shape[1]==8 and not b.isna().any().any()
 assert set(zip(b.source,b.grid))==set(zip(read('cross').source,read('cross').grid))
 save('turn_summary',[dict(grid=g,mode=m,base=ref,**compare(x,m,ref)) for g,x in [('all',b),*b.groupby('grid')] for m,ref in [('blind','upright'),('search','blind'),('aug','search'),('control','aug'),('rotated','control'),('rotated','aug')]])
def main():
 c=unique('cross')
 sw=unique('stable_width')
 assert unique('stable')[['fast','trigger']].equals(sw[['fast','trigger']])
 results=[];quota=[];drift=[]
 for study,cols in [('widths',['fast','hit1','hit4','hit8','hit16','hit32','hit64','hit128']),('ladder',['fast','loop','beam','repair','undo']),('architecture',['gate','color','cnn','fixed','sum','mlp','transformer']),('cross',['fast','search','strip','strip_search'])]:
  z=unique({'ladder':'stable','widths':'stable_width'}.get(study,study))
  assert z.index.equals(c.index) and not z[cols].isna().any().any()
  assert (z[cols].ge(0)&z[cols].le(z.index.get_level_values('grid').to_numpy()**2,axis=0)).all().all()
  if study=='widths':assert (z.hit32==z.hit32b).all() and (z.hit32==z.hit32c).all()
  for m in read('cross').model.unique():
   d=z.loc[m].reset_index()
   assert len(d)==544 and d.source.nunique()==182
   if study=='ladder':
    d=d.merge(sw.loc[m].reset_index()[['source','grid','valid','conflicts','risk','benefit']],on=['source','grid'],validate='one_to_one')
    pool=d[d.trigger==1].sort_values(['source','grid'])
    diff=(d.undo==d.grid**2).astype(int)-(d.fast==d.grid**2).astype(int)
    for n in [15,30,60,len(pool)]:
     for method in ['random','rule','risk','benefit','hybrid']:
      t=pool.copy()
      if method=='random':gain=diff[t.index].mean()*n;cost=t.undo_ms.mean()*n
      else:
       if method in ('rule','hybrid'):
        t['rank']=np.where((t.valid==0)&(method=='hybrid'),t.benefit,t.conflicts)
        u=t.sort_values(['valid','rank','source','grid'],ascending=[True,False,True,True]).head(n)
       else:u=t.sort_values(method,ascending=False,kind='stable').head(n)
       gain=diff[u.index].sum();cost=u.undo_ms.sum()
      quota.append(dict(model=m,quota=n,method=method,exact=(d.fast==d.grid**2).sum()+gain,extra_s=cost/1000))
   for col,other in [(cols[0],'fast')]+([('undo','search')] if study=='ladder' else []):
    a=d[col].to_numpy();b=c.loc[m,other].to_numpy()
    drift.append(dict(study=study,model=m,method=col,different_piece_counts=int(sum(a!=b)),different_exact=int(sum((a==d.grid**2)!=(b==d.grid**2)))))
   for g,x in [('all',d),*d.groupby('grid')]:
    for col in cols:
     rec=dict(study=study,model=m,grid=g,method=col,**compare(x,col,cols[0]))
     if study in ['ladder','widths']:
      hot=x[x.trigger==1]
      if study=='widths':
       t=hot['ms'+col[3:]]-hot.ms if col!='fast' else hot.ms*0
      else:t=hot[col+'_ms'] if col!='fast' else hot.undo_ms*0
      rec.update(trigger=len(hot),mean_extra_ms=t.sum()/len(x),median_trigger_ms=t.median(),p95_trigger_ms=t.quantile(.95))
     results.append(rec)
 save('audit',results);save('repeat_check',drift);save('quota_new',quota)
if __name__=='__main__':
 multi();multi('longfix',7);multi('paired_fix',7);rotation();main()




