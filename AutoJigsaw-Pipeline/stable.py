from deterministic import *
from solve20 import beam,best,repair
from time import perf_counter as now
nets=dict(models())
dest=root/'study/stable.csv'
done=set()
if dest.exists():
 with dest.open() as f:done={(r['model'],r['source'],int(r['grid'])) for r in csv.DictReader(f)}
with dest.open('a',newline='') as f,torch.inference_mode():
 w=csv.writer(f)
 if not f.tell():w.writerow('model source grid trigger fast loop beam repair undo loop_ms beam_ms repair_ms undo_ms'.split())
 for i,(s,g,x) in enumerate(samples()):
  for m,net in nets.items():
   if (m,s,g) in done:continue
   st=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
   st2=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
   assert torch.equal(st.scores['gate'],st2.scores['gate'])
   k,c,b,d=initial(dict(k=x['kinds'],a=x['a'],b=x['b'],gate=-st.scores['gate'].cpu().numpy()))
   def hit(z):return int((z[tuple(x['positions'].T)]==np.arange(g*g)).sum()) if legal(z,k) else 0
   l=a=r=u=b;times=[0]*4
   if d['trigger']:
    t=now()
    loop=asm(k,reason.verify_routes(c,k))[0]
    l=best([b,loop],c,k);times[0]=now()-t
    a=best([b,loop]+[beam(k,c,32,j,True)[0] for j in (0,2)],c,k);times[1]=now()-t
    r=repair(a,k,c);times[2]=now()-t
    u=augment(k,c,r,{},'gate');times[3]=now()-t
   w.writerow([m,s,g,int(d['trigger']),*map(hit,[b,l,a,r,u]),*[1000*q for q in times]])
   f.flush()
  if i%25==0:print(i)

