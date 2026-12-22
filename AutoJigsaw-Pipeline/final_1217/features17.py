from common17 import *
from common17 import _positions
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import threading, requests,traceback
from PIL import Image
from scipy import ndimage
thread=threading.local()
REV=read(S/'verified.json')['revision']
def inputs(r):
 local=S/'warmup'/key(r)
 def fetch(f):
  if (local/f).exists():return (local/f).read_bytes()
  if not hasattr(thread,'client'):thread.client=requests.Session()
  for i in range(4):
   try:
    url=f"https://huggingface.co/datasets/ShawnLi02/JigShape-Train/resolve/{REV}/train/grid_{r['grid']}x{r['grid']}/{r['source']}/{f}"
    a=thread.client.get(url,timeout=(6,18));a.raise_for_status()
    if f.endswith('png'):assert a.content[-8:-4]==b'IEND'
    else:assert json.loads(a.content)['instance_id']==r['source']
    return a.content
   except Exception:
    if i==3:raise
    time.sleep(i+.3)
 x,y=fetch('layout.png'),fetch('ground_truth.json')
 if 'truth_blob' in r:
  assert hashlib.sha256(x).hexdigest()==r['layout_sha256'] and hashlib.sha1(f'blob {len(y)}\0'.encode()+y).hexdigest()==r['truth_blob']
 return x,y
def tiles(rgb,g):
 step=(rgb.shape[1]-12)//g
 return rgb[:g*step,:g*step].reshape(g,step,g,step,3).transpose(0,2,1,3,4).reshape(-1,step,step,3)
@lru_cache(None)
def profile(g):
 with np.load(S/'shapes.npz',allow_pickle=False) as a:return a['profile'+str(g)]
def native(rgb,g,k):
 t=tiles(rgb,g);p=(t.shape[1]-128)//2
 arr=[]
 for s in range(4):
  z=np.rot90(t,s,axes=(1,2))
  ix=profile(g)[s,k[:,s]]
  arr.append(z[np.arange(len(k))[:,None,None],ix[:,None]+np.arange(3)[None,:,None],np.arange(p,p+128)])
 return np.stack(arr,axis=1)
def save_features(r,b,m):
 x,y=b;g=r['grid']
 sample,geo=extract_layout(BytesIO(x),g)
 with torch.inference_mode():state=m.score_static(sample)
 rgb,zones,_=reobserve.cells(BytesIO(x),g)
 k,changes=reobserve.infer_types(zones,reobserve.templates(g)[0],g)
 others=dict()
 if not np.array_equal(k,geo['kinds']):
  # Store a second learned observation when the two masks disagree.
  sample2,_,_=reobserve.reconstruct(BytesIO(x),g)
  with torch.inference_mode():st=m.score_static(sample2)
  others.update(alt_a=sample2['a'].astype('int16'),alt_b=sample2['b'].astype('int16'),alt_gate=-st.scores['gate'].numpy())
 a=sample['a'].astype('int16');b=sample['b'].astype('int16')
 data=dict(a=a,b=b,emb=state.edge_embeddings.numpy(),c=state.costs.numpy(),gate=-state.scores['gate'].numpy(),k=geo['kinds'],kt=k.astype('int8'),native=native(rgb,g,k),sha=hashlib.sha256(x).hexdigest(),pos=_positions(y,r),**others)
 path=D/'obs'/(key(r)+'.npz')
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**data)
 tmp.replace(path)
