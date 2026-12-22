from data20 import *
import time,traceback,concurrent.futures as cf
import features17 as f
from common17 import JigsawNetwork,prepare_templates,torch
def start():
 prepare_templates(read(SRC/'train.json'),TEST)
 model=JigsawNetwork().eval()
 model.load_state_dict(torch.load(WEIGHT,weights_only=True,map_location='cpu')['network_state'])
 return model
def main():
 name,i,count=sys.argv[1:4]
 parts=PARTS[name][int(i)::int(count)]
 parts=[r for r in parts if not obs(r).exists()]
 if len(sys.argv)>4:parts=parts[:int(sys.argv[4])]
 if not parts:print('No missing inputs');return
 (OUT/'obs').mkdir(parents=True,exist_ok=True)
 f.D=OUT
 net=start()
 t=time.monotonic();print('started',i,len(parts))
 def download(r):
  try:return f.inputs(r)
  except Exception as e: print('download error',key(r),str(e)[:125]);return None
 with cf.ThreadPoolExecutor(max_workers=4) as pool:
  futs={pool.submit(download,r):r for r in parts[:7]}
  completed=0
  while futs:
   done,_=cf.wait(futs,return_when=cf.FIRST_COMPLETED)
   for fut in done:
    r=futs.pop(fut);res=fut.result()
    if res is not None:
     try:
      f.save_features(r,res,net)
      if completed%20==0:print(completed,key(r),round(time.monotonic()-t,2),flush=True)
     except Exception:traceback.print_exc()
    if completed+7<len(parts): 
     rr=parts[completed+7];futs[pool.submit(download,rr)]=rr
    completed+=1
    del res
 remaining=[key(r) for r in parts if not obs(r).is_file()]
 print('DONE',len(parts),len(remaining),remaining[:5],flush=True)
 if remaining:sys.exit(2)
if __name__=='__main__':main()

