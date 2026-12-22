"""One-case example -> --part dev --limit 6. Prediction generation never opens labels."""
import argparse,traceback
from engine20 import *
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--part',choices=PARTS,required=True)
 p.add_argument('--index',type=int,default=0);p.add_argument('--workers',type=int,default=1)
 p.add_argument('--force',action='store_true');p.add_argument('--limit',type=int)
 p.add_argument('--wait',type=int,default=0)
 q=p.parse_args()
 dest=OUT/('force' if q.force else 'pred')/q.part
 full=PARTS[q.part][q.index::q.workers][:q.limit]
 t=time.time();done=0
 while True:
  missed=0
  for row in full:
   f=dest/(key(row)+'.json')
   if f.exists():continue
   if not obs(row).exists():missed+=1;continue
   try:
    a=analyze(features(row),q.force)
    save(f,a)
    if done<3 or done%40==0:print(q.part,done,key(row),a['ms']['ablation_ms'],a['diag']['trigger'],len(a['boards']),round(time.time()-t,2),flush=True)
    done+=1
   except Exception:
    print('failed',key(row),flush=True);raise
  if not missed or time.time()-t>=q.wait:break
  time.sleep(8)
 print('done',q.part,len(full),missed,round(time.time()-t,2),flush=True)
 if missed:raise RuntimeError('Missing observations')
if __name__=='__main__':main()

