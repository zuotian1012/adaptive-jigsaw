"""Select a frozen snapshot and split. The solver only sees arrays without labels."""
from pathlib import Path
import sys, os, json, hashlib, csv, numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'final_1217'
SRC=BASE/'experiments'/'separated'
sys.path.insert(0,str(BASE))
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return str(r['grid'])+'-'+r['source']
def save(p,a):
 p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
 t.replace(p)
def setup():
 half=SRC/'half'/'model.pt'
 ckpt=Path(os.getenv('JIG_WEIGHT',str(half))).resolve()
 digest=sha(ckpt)
 old=read(SRC/'half'/'snapshot.json')['model']
 assert sha(half)==old
 verified=read(SRC/'verified.json')
 assert all(sha(SRC/(n+'.json'))==verified[n] for n in ['train','test'])
 folder=ROOT/('half' if digest==old else digest[:16])
 return ckpt,digest,digest==old,folder
WEIGHT,DIGEST,HALF,OUT=setup()
TEST=read(SRC/'test.json')
SS=read(BASE/'split.json')
PARTS={g:SS[g] for g in ['fit','dev','panel']}
PARTS['test']=TEST
def obs(r):
 old=BASE/'obs'/(key(r)+'.npz')
 if HALF and old.is_file():return old
 return OUT/'obs'/(key(r)+'.npz')
def features(r):
 with np.load(obs(r),allow_pickle=False) as a:
  z={k:a[k] for k in a.files if k not in ('pos','c','emb')}
 if 'layout_sha256' in r: assert str(z['sha'])==r['layout_sha256']
 return z
def truth(r):
 with np.load(obs(r),allow_pickle=False) as a:p=a['pos']
 g=r['grid']
 assert np.array_equal(np.sort(p[:,0].astype(int)*g+p[:,1]),np.arange(g*g))
 b=np.empty((g,g),int);b[p[:,0],p[:,1]]=np.arange(len(p))
 return b
def rows(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(path,rs):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
if __name__=='__main__':
 assert len({key(r) for r in TEST})==1500
 tr=read(SRC/'train.json')
 assert not {r['source'] for r in tr} & {r['source'] for r in TEST}
 mk=lambda a:{r['source'] for r in a}
 assert not mk(PARTS['fit'])&mk(PARTS['dev'])
 if HALF:assert not mk(PARTS['panel'])&mk(tr[:44992])
 print(WEIGHT,DIGEST)
 print({k:(len(v),sum(obs(r).exists() for r in v)) for k,v in PARTS.items()})
 print('reopened missing',sum(not obs(r).exists() for r in rows(BASE/'replay_cases.csv') if r['reopened']=='True'))

