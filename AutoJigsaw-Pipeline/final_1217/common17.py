from pathlib import Path
import sys,os,time,json,hashlib,random,csv
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'experiments'))
import compare,reason,reobserve
from compare import np,torch,cv2,extract_layout,JigsawNetwork
from autojigsaw.assembly import _as_board,_energy
from autojigsaw.data_stream import _positions
from separated_eval import prepare_templates
from scipy.optimize import linear_sum_assignment
from io import BytesIO
cv2.setNumThreads(1);torch.set_num_threads(1)
S=D/'experiments/separated'
H=S/'half'
read=lambda p:json.loads(p.read_bytes())
def save(p,data):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
 tmp.replace(p)
def key(r):return f"{r['grid']}-{r['source']}"
def model():
 m=JigsawNetwork()
 m.load_state_dict(torch.load(H/'model.pt',map_location='cpu',weights_only=True)['network_state'])
 return m.eval()
