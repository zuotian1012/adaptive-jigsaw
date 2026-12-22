"""Score only after every prediction in the requested split has been committed."""
from data20 import *
from collections import Counter,defaultdict
FLAGS=['gate_L1B0S0','gate_L0B1S0','gate_L1B1S0','gate_L1B1S1','shape_quick','shape_L1B1S1','pixel','mix_quick','mix_L1B0S0','mix_L0B1S0','mix_L1B1S0','mix_L1B1S1','joint']
def location(split):return OUT/('force' if split in ('dev','panel') else 'pred')/split
def score(split,subset=None):
 source=PARTS[split] if subset is None else subset
 folder=location(split)
 files=[folder/(key(r)+'.json') for r in source]
 assert all(p.exists() for p in files),(split,'pending',sum(not p.exists() for p in files))
 if HALF and split=='test':
  old={key(v):v for v in rows(SRC/'half'/'cases.csv')}
  prev={key(v):v for v in rows(BASE/'replay_cases.csv')}
 else:old=None
 scored=[];check=hashlib.sha256()
 for r,path in zip(source,files):
  x=path.read_bytes();check.update(x);p=json.loads(x)
  assert p['weights']==DIGEST and p['layout_sha']==r.get('layout_sha256',p['layout_sha'])
  gt=truth(r);n=gt.size
  hits=[]
  for b in p['boards']:
   a=np.asarray(b);assert a.shape==gt.shape and np.array_equal(np.sort(a.ravel()),np.arange(n))
   hits.append(int((a==gt).sum()))
  methods={k:(hits[idx] if idx>=0 else 0) for k,idx in p['codes'].items()}
  diag=p['diag'];trig=diag['trigger']
  if not trig:
   assert p['codes']['fast']!=-1
  if old:
   orig=old[key(r)]
   methods['old_fast_em']=int(orig['quick_em']=='True')*n
   methods['old_fast_valid']=int(orig['quick_valid']=='True')*n
   methods['old_review']=int(orig['final_hits']);methods['old_replay']=int(prev[key(r)]['final'])
  scored.append(dict(source=r['source'],grid=r['grid'],n=n,trigger=int(trig),valid=int(p['codes']['fast']>=0),
                     components=diag['components'],gap=diag['gap'],conflicts=diag['conflicts'],changed=diag.get('changed_edges',-1),
                     first_ms=p['ms']['first'],cost_ms=p['ms']['ablation_ms'],**methods))
 if old:
  changes=[dict(id=key(v),old_em=int(v['old_fast_em']==v['n']),new_em=int(v['fast']==v['n']),old_valid=int(v['old_fast_valid']==v['n']),new_valid=v['valid']) for v in scored if (v['old_fast_em']==v['n'])!=(v['fast']==v['n']) or (v['old_fast_valid']==v['n'])!=bool(v['valid'])]
  save(OUT/'legacy_diff.json',changes)
  print('old fast differences',len(changes))
 return scored,[k for k in methods if not k.startswith('old_fast')],check.hexdigest()
def metrics(ss,method,base='fast'):
 n=len(ss);ok=[v[method]==v['n'] for v in ss];old=[v[base]==v['n'] for v in ss]
 return dict(n=n,em=sum(ok),pa=sum(v[method] for v in ss)/sum(v['n'] for v in ss),
             gains=sum(a and not b for a,b in zip(ok,old)),losses=sum(not a and b for a,b in zip(ok,old)))
def ci(ss,method,base):
 groups=defaultdict(list)
 for x in ss:groups[x['source']].append(int(x[method]==x['n'])-int(x[base]==x['n']))
 sizes=np.array([len(v) for v in groups.values()])
 a=np.array([sum(v) for v in groups.values()])
 idx=np.random.default_rng(41017).integers(0,len(a),size=(10000,len(a)))
 rate=a[idx].sum(1)*100/sizes[idx].sum(1)
 return {'gain_pp':float(a.sum()*100/len(ss)),'ci95_pp':np.quantile(rate,[.025,.975]).tolist(),'positive_sources':int((a>0).sum()),'negative_sources':int((a<0).sum())}
def main(split):
 results,cols,signature=score(split)
 sections={}
 for g in [0,4,8,16]:
  subset=[x for x in results if g==0 or x['grid']==g]
  if not subset:continue
  sections[g]={k:metrics(subset,k) for k in cols}
 pairs=[('gate_L1B1S1','fast'),('shape_L1B1S1','gate_L1B1S1'),('mix_L1B1S1','shape_L1B1S1'),('mix_L1B1S1','mix_quick'),('joint','fast'),('mix_beam','mix_narrow'),('gate_beam','gate_narrow'),('joint','mix_L1B1S1')]
 if 'old_replay' in cols:pairs.extend([('joint','old_replay'),('joint','old_review')])
 delta={x+' vs '+y:{**metrics(results,x,y),**ci(results,x,y)} for x,y in pairs}
 save(OUT/(split+'_summary.json'),dict(rows=len(results),sha=signature,triggers=sum(v['trigger'] for v in results),methods=sections,paired=delta))
 writecsv(OUT/(split+'_hits.csv'),results)
 print(split,len(results),sum(v['trigger'] for v in results),'review')
 print({k:sections[0][k]['em'] for k in ['fast','gate_narrow','gate_beam','mix_narrow','mix_beam',*FLAGS]})
 print({g:r['joint'] for g,r in sections.items()})
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)



