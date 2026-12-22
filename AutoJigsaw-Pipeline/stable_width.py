from deterministic import *
route=torch.load(root/'reference/half/benefit.pt',weights_only=True,map_location='cpu')
router=torch.nn.Sequential(torch.nn.Linear(18,24),torch.nn.ReLU(),torch.nn.Linear(24,4))
router.load_state_dict(route['state'])
from solve20 import beam,best
from time import perf_counter as now
nets=dict(models())
out=root/'study/stable_width.csv'
done=set()
if out.exists():
 with out.open() as f:done={(r['model'],r['source'],int(r['grid'])) for r in csv.DictReader(f)}
with out.open('a',newline='') as f,torch.inference_mode():
 w=csv.writer(f)
 widths=[1,4,8,16,32,64,128,32,32]
 if not f.tell():w.writerow(['model','source','grid','trigger','fast','ms','valid','conflicts','risk','benefit']+[v+str(i) for i in widths[:7]+['32b','32c'] for v in ['hit','ms']])
 for i,(s,g,x) in enumerate(samples()):
  for m,net in nets.items():
   if (m,s,g) in done:continue
   t=now()
   st=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
   z=dict(k=x['kinds'],a=x['a'],b=x['b'],gate=-st.scores['gate'].cpu().numpy())
   k,c,b,d=initial(z)
   dur=(now()-t)*1000
   def hit(a):return int((a[tuple(x['positions'].T)]==np.arange(g*g)).sum()) if a is not None and legal(a,k) else 0
   row=[hit(b),dur]*len(widths)
   if d['trigger']:
    for j in np.random.default_rng(i+741).permutation(len(widths)):
     t=now()
     a=best([b]+[beam(k,c,widths[j],turn,True)[0] for turn in [0,2]],c,k)
     dt=(now()-t)*1000
     row[2*j:2*j+2]=hit(a),dt+dur
   pr=(router((torch.tensor(d['x'])-route['mu'])/route['sd'])-route['pos'].log()).sigmoid()
   w.writerow([m,s,g,int(d['trigger']),hit(b),dur,int(b is not None),d['conflicts'],float(pr[0]),float(pr[1]),*row]);f.flush()
  if i%25==0:print(i)

