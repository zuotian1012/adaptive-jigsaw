"""Run from repository directory. Assign JIG_WEIGHT before starting. Dry-run unless --run."""
from data20 import *
import subprocess,argparse,concurrent.futures as cf
def run(*tokens):
 print(' '.join(map(str,tokens)),flush=True)
 subprocess.run([sys.executable,'-u','-B',*map(str,tokens)],cwd=ROOT,check=True)
def stage(group,workers):
 with cf.ThreadPoolExecutor(workers) as pool:
  jobs=[pool.submit(run,'features20.py',group,i,workers) for i in range(workers)]
  for job in jobs:job.result()
 flags=['--force'] if group in ('dev','panel') else []
 run('run20.py','--part',group,*flags)
 run('extend20.py',group)
 run('measure20.py',group)
 run('scorefull20.py',group)
def main():
 arg=argparse.ArgumentParser()
 arg.add_argument('--run',action='store_true')
 arg.add_argument('--workers',type=int,default=2,choices=range(1,6))
 arg.add_argument('--half-extras',action='store_true')
 q=arg.parse_args()
 print('Weight',WEIGHT,DIGEST,'destination',OUT)
 if q.half_extras and not HALF:raise ValueError('Original auxiliary splits only verified for half model')
 files=['engine20.py','beam20.py','undo20.py','features20.py','solve20.py','extend20.py','run20.py','data20.py','measure20.py','scorefull20.py',str(BASE/'solver17.py'),str(BASE/'features17.py'),str(BASE/'experiments/reason.py'),str(BASE/'AutoJigsaw-mini/autojigsaw/network.py')]
 info=dict(digest=DIGEST,protocol='dec20-v1',test=sha(SRC/'test.json'),code={Path(f).name:sha(ROOT/f) for f in files})
 lock=OUT/'protocol.json'
 ref=ROOT/'half/protocol.json'
 if ref.exists():assert read(ref)['code']==info['code'],'code changed: use separate copy for a new protocol'
 if lock.exists():assert read(lock)==info,'do not reuse old outputs after changes'
 if not q.run:return
 if not lock.exists():save(lock,info)
 if q.half_extras:
  for p in ['fit','dev','panel']:stage(p,q.workers)
 stage('test',q.workers)
 if q.half_extras:
  run('router20.py','fit','dev','panel','test')
  run('seeds20.py')
  run('timing20.py')
  run('cost20.py')
 if (OUT/'test_policy.json').exists() or not HALF:run('dashboard20.py')
if __name__=='__main__':main()

