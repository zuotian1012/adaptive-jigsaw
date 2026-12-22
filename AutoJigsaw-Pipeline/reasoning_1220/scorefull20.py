from measure20 import *
ADD=['gate_path','gate_dfs','gate_noundo','gate_undo','mix_path','mix_dfs','mix_noundo','mix_undo','joint_noundo','joint_undo']
BASECOLS=['fast','gate_L1B0S0','gate_L0B1S0','gate_L1B1S0','gate_L1B1S1','gate_noundo','gate_undo','shape_quick','shape_L1B1S1','pixel','mix_quick','mix_L1B0S0','mix_L0B1S0','mix_L1B1S0','mix_L1B1S1','mix_noundo','mix_undo','joint','joint_noundo','joint_undo']
def obtain(split):
 d=OUT/'undo'/split
 table=rows(OUT/(split+'_hits.csv'))
 source=PARTS[split];assert len(table)==len(source)
 assert all((d/(key(r)+'.json')).exists() for r in table if int(r['trigger']) or split in ['dev','panel'])
 res=[];counts=Counter()
 for r,v in zip(source,table):
  assert key(v)==key(r)
  c={k:int(x) if k not in ['grid','source','gap','first_ms','cost_ms'] else x for k,x in v.items()}
  c['grid']=int(c['grid'])
  if c['trigger'] or split in ['dev','panel']:
   pred=read(d/(key(r)+'.json'));gt=truth(r)
   assert pred['weights']==DIGEST and pred['layout_sha']==r.get('layout_sha256',pred['layout_sha'])
   for nm in ADD:
    b=pred['boards'][nm]
    if b is not None:
     assert np.array_equal(np.sort(np.ravel(b)),np.arange(c['n'])) and np.shape(b)==gt.shape
    c[nm]=0 if b is None else int(np.sum(np.asarray(b)==gt))
   for tag in ['gate','mix']:
    a=pred['traces'][tag]
    if a.get('pop',0)>0:
     counts[tag+'_rolled']+=1
     if a['first']>0:counts[tag+'_solved_after_rollback']+=1
  else:c.update({nm:c['fast'] for nm in ADD})
  res.append(c)
 return res,dict(counts)
def main(split):
 raw,counts=obtain(split)
 # Use same trigger on each ablation, even when all arms were also run unconditionally.
 names=BASECOLS+['gate_path','gate_dfs','mix_path','mix_dfs','gate_narrow','gate_beam','mix_narrow','mix_beam','gate_L0B1S1','gate_L1B0S1','mix_L0B1S1','mix_L1B0S1']
 full=names+(['old_review','old_replay'] if 'old_review' in raw[0] else [])
 res=[]
 for row in raw:
  a=dict(row)
  if not a['trigger']:
   for n in names:a[n]=a['fast']
  res.append(a)
 def summarize(xx):return {n:metrics(xx,n) for n in full}
 s={str(g):summarize([r for r in res if not g or r['grid']==g]) for g in [0,*sorted(set(r['grid'] for r in res))]}
 delta={}
 for a,b in [('gate_undo','fast'),('gate_undo','gate_noundo'),('mix_undo','mix_noundo'),('joint_undo','joint_noundo'),('mix_undo','mix_quick'),('joint_undo','fast'),('mix_undo','gate_undo'),('gate_beam','gate_narrow'),('mix_beam','mix_narrow'),('joint_undo','joint')]+([('joint_undo','old_review'),('joint_undo','old_replay')] if 'old_review' in raw[0] else []):
  delta[a+' vs '+b]=dict(**metrics(res,a,b),**ci(res,a,b))
 groups={}
 for nm,sub in [('no_board',[r for r in res if not r['valid']]),('wrong',[r for r in res if r['valid'] and r['fast']<r['n']]),('clean',[r for r in res if r['fast']==r['n']])]:
  if sub:groups[nm]=summarize(sub)
 report=dict(n=len(res),trigger=sum(x['trigger'] for x in res),by_grid=s,difference=delta,by_error=groups,undo_calls=counts)
 if split in ['dev','panel']:report['unconditional']=summarize(raw)
 save(OUT/(split+'_final.json'),report)
 writecsv(OUT/(split+'_final.csv'),res)
 print(split,'trigger',report['trigger'],counts)
 print([k+':'+str(s['0'][k]['em']) for k in BASECOLS])
 print('gains and losses over fast',s['0']['joint_undo'])
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)

