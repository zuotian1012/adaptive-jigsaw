"""Run E1, retaining derived edge tables for paired confidence evaluation."""
import os, sys, time, contextlib, traceback, argparse
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, as_completed
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",MPLBACKEND="Agg")
from scripts.evaluate_system import save,read,model_for,np,torch,static_search
from autojigsaw.data_stream import build_sample,FetchError,ExtractionError,REVISION
import cv2
from unittest.mock import patch
from autojigsaw import assembly

base=root/"runs/confidence304"
cache=base/"inputs"
weight=root/"weights/chosen.pt"
digest=read(root/"weights/SHA256.json")["chosen.pt"]

def initialize(device, directory):
    global model, cache
    cache = directory
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model,sha=model_for(SimpleNamespace(checkpoint=weight,device=device))
    assert sha==digest

@torch.inference_mode()
def run(job):
    i,spec=job
    dest=cache/f"{i:04d}.json"
    old = None
    if i < 304 and (root/f"runs/dev304/{i:04d}.json").exists():
        old=read(root/f"runs/dev304/{i:04d}.json")
        assert old["spec"]==spec and old["revision"]==REVISION and old["checkpoint"]==digest
    for attempt in range(4):
        try:
            sample,geom=build_sample(spec,return_geometry=True)
            break
        except FetchError:
            if attempt==3: raise
            time.sleep(2**attempt)
        except ExtractionError as exc:
            if cache.parent.name!="ablation1000":
                raise
            save(dest,dict(spec=spec,checkpoint=digest,status="extraction_failed",error=str(exc),
                           layout_sha256=exc.layout_sha256,target_sha256=exc.target_sha256))
            return
    layout, target = str(sample["input_sha256"]), str(sample["target_sha256"])
    assert layout == spec.get("layout_sha256",layout)
    if old is not None:
        assert (layout,target)==(old["layout_sha256"],old["target_sha256"])
    ids=geom["identities"]
    assert np.array_equal(ids[:,0]*4+ids[:,1],sample["a"])
    assert np.array_equal(ids[:,2]*4+ids[:,3],sample["b"])
    t=time.perf_counter()
    state=model.score_static({k:sample[k] for k in ("patches","a","b","color","shape")})
    scores={m:-state.scores[m].cpu().numpy() for m in ("gate","fixed")}
    row=dict(spec=spec,device=str(state.scores["gate"].device),checkpoint=digest,
             layout_sha256=layout,target_sha256=target,raw={},
             neural_seconds=time.perf_counter()-t,results={})
    arrays=dict(kinds=geom["kinds"],ids=ids,positions=sample["positions"],**scores)
    with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink):
        for method,costs in scores.items():
            original = assembly.enforce_layout
            def capture(result,*args):
                row["raw"][method] = dict(status=result["status"],pieces=result["pieces"])
                return original(result,*args)
            with patch.object(assembly,"enforce_layout",capture):
                result,candidates,_=static_search(geom,costs)
            row["results"][method]=result
            arrays[method+"_boards"]=np.asarray([b for _,b in candidates],dtype=np.int16)
    np.savez_compressed(dest.with_suffix(".npz"),**arrays)
    save(dest,row)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full-validation",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    specs=read(root/"data/dev304.json")
    assert len(specs)==304 and specs==read(root/"data/dev48.json")+read(root/"data/dev256.json")
    if args.full_validation:
        base=root/"runs/ablation1000"
        cache=base/"inputs"
        specs += read(root/"data/test96.json")+read(root/"data/holdout600.json")
        sources={s["source"] for s in specs}
        assert len(sources)==250 and len(specs)==1000
        assert {(s["source"],s["grid"],s["split"]) for s in specs} == {
            (s,g,"validation") for s in sources for g in (4,8,12,16)}
        if (base/"manifest.json").exists():
            assert read(base/"manifest.json")==specs
        else:
            save(base/"manifest.json",specs)
    config=dict(device=args.device,torch=torch.__version__,revision=REVISION,checkpoint=digest,
                workers=args.workers,threads=1,device_name=torch.cuda.get_device_name() if args.device=="cuda" else "CPU")
    cache.mkdir(parents=True,exist_ok=True)
    if (base/"settings.json").exists(): assert read(base/"settings.json")==config
    else: save(base/"settings.json",config)
    jobs=[(i,s) for i,s in enumerate(specs) if not (cache/f"{i:04d}.json").exists()]
    failed=[]
    start=time.monotonic()
    with ProcessPoolExecutor(config["workers"],initializer=initialize,initargs=(args.device,cache)) as pool:
        tasks={pool.submit(run,j):j[0] for j in jobs}
        for n,f in enumerate(as_completed(tasks),1):
            try: f.result()
            except Exception:
                failed.append(tasks[f])
                traceback.print_exc()
            if n<=3 or n%10==0: print(n,len(jobs),round(time.monotonic()-start),flush=True)
    if failed: raise SystemExit(f"Incomplete: {failed}")
