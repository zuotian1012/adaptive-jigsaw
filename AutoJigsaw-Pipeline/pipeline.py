"""Team entry point. No downloads unless explicitly running the full evaluation."""
from pathlib import Path
import argparse,os,sys,subprocess,json,csv,hashlib
root=Path(__file__).resolve().parent
app=root/'reasoning_1220'
def read(p):return json.loads(p.read_bytes())
def collect():
 folders=[root/'reference'/'half']+sorted(p.parent for p in app.glob('*/test_final.json'))
 names=['fast','gate_undo','mix_quick','mix_undo','joint_undo']
 table=[]
 for p in folders:
  data=read(p/'test_final.json')
  protocol=read(p/'protocol.json')
  if data['n']!=1500 or protocol['test']!=read(root/'final_1217/experiments/separated/verified.json')['test']:
   raise ValueError('Different evaluation manifest: '+str(p))
  for g in ['0','4','8','16']:
   for k in names:
    a=data['by_grid'][g][k]
    table.append([p.parent.name+'/'+p.name,protocol['digest'],g if g!='0' else 'all',k,a['n'],a['em'],round(100*a['em']/a['n'],4),round(a['pa']*100,4),a['gains'],a['losses']])
 out=root/'comparison.csv'
 with out.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['run','model_sha256','grid','policy','n','exact','EM_percent','PA_percent','rescued_vs_fast','lost_vs_fast']);w.writerows(table)
 print('Saved',out)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--weight',type=Path,help='checkpoint with network_state (default: bundled half checkpoint)')
 p.add_argument('--workers',type=int,choices=range(1,6),default=2)
 group=p.add_mutually_exclusive_group()
 group.add_argument('--check',action='store_true',help='offline smoke test (default)')
 group.add_argument('--run',action='store_true',help='full fixed-orientation comparison on 1500 puzzles')
 group.add_argument('--half-extras',action='store_true',help='full evaluation plus original auxiliary experiments, half checkpoint only')
 group.add_argument('--collect',action='store_true',help='combine completed results')
 args=p.parse_args()
 if args.collect:return collect()
 if args.weight is not None:os.environ['JIG_WEIGHT']=str(args.weight.resolve(strict=True))
 else:os.environ.pop('JIG_WEIGHT',None)
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 sys.path.insert(0,str(app))
 from data20 import OUT,DIGEST,HALF,save
 print('Checkpoint',DIGEST,'Output folder',OUT,flush=True)
 if args.run or args.half_extras:
  if args.half_extras and not HALF:raise SystemExit('The optional training split is verified for the half checkpoint only.')
  cmd=[sys.executable,'-B','-u','rerun20.py','--workers',str(args.workers),'--run']
  if args.half_extras:cmd.append('--half-extras')
  subprocess.run(cmd,cwd=app,check=True)
  collect()
  return
 from solve20 import load_model,solve
 from common17 import torch,cv2
 print('PyTorch',torch.__version__,'OpenCV',cv2.__version__)
 image=(root/'example'/'layout.png').read_bytes()
 net=load_model()
 answer=solve(net,image,8,'mix_undo')
 if HALF and (answer['board'] is None or sorted(i for row in answer['board'] for i in row)!=list(range(64))):
  raise RuntimeError('Bundled model did not produce a valid 8x8 board. Check dependency versions.')
 dest=OUT/'offline_demo.json'
 save(dest,answer)
 print('Offline check:',answer['status'],answer['trace']['actions'],'->',dest)
 print('The example is for integration testing only. The 1500-puzzle run has not been started.')
if __name__=='__main__':main()

