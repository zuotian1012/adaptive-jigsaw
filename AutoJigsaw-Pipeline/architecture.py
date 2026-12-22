from cross import *
from cross import _as_board
def run():
 nets=dict(models())
 dest=root/'study/architecture.csv'
 done=set()
 if dest.exists():
  with dest.open() as f:done={(r['model'],r['source'],int(r['grid'])) for r in csv.DictReader(f)}
 with dest.open('a',newline='') as f,torch.inference_mode():
  w=csv.writer(f)
  if not f.tell():w.writerow('model source grid gate color cnn fixed sum mlp transformer'.split())
  for i,(s,g,x) in enumerate(samples()):
   k=x['kinds']
   def hit(b):
    if not legal(b,k):return 0
    return int((b[tuple(x['positions'].T)]==np.arange(g*g)).sum())
   for m,net in nets.items():
    if (m,s,g) in done:continue
    st=net.score_static({j:x[j] for j in ('a','b','patches','color','shape')})
    z=dict(k=k,a=x['a'],b=x['b'])
    row=[]
    for cost in (-st.scores['gate'],st.costs[:,0],st.costs[:,2],-st.scores['fixed']):
     _,cc,bb,_=initial(dict(z,gate=cost.cpu().numpy()))
     row.append(hit(bb))
    proposals=add_swap_candidates([('base',bb)],cc,k,12) if bb is not None else []
    for mode in ('sum','mlp','transformer'):
     pred=rerank(net,st,proposals,mode=mode)
     row.append(hit(_as_board(pred['pieces'],g)) if pred else hit(bb))
    w.writerow([m,s,g,*row]);f.flush()
   if i%25==0:print(i)
run()
