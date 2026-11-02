"""Run bounded input-only diagnostics in separate processes, keeping baseline intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from adaptive_jigsaw.evaluation.mismatch import ROOT, read, write


def run_one(args):
    index, spec, out = args
    target = out/'probes'/f"{spec['grid']}x{spec['grid']}-{spec['category']}-{spec['sample_id']}"
    command = [sys.executable,'-m','adaptive_jigsaw.evaluation.edge_probe',str(out/'probe_selection.json'),str(index),str(target)]
    log = target.with_suffix('.log')
    with log.open('w',encoding='utf-8') as stream:
        process = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'))
        try:
            code = process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=stream,stderr=stream,check=False)
            process.wait(timeout=15)
            code = 124
    result = {'index':index,'spec':spec,'returncode':code,'output':str(target),'log':str(log)}
    print(f"{spec['grid']} {spec['category']} {spec['sample_id']}: exit {code}",flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('analysis_dir',type=Path)
    args = parser.parse_args()
    out = args.analysis_dir.resolve()
    (out/'probes').mkdir(exist_ok=False)
    selection = read(out/'probe_selection.json')['samples']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_one,[(i,s,out) for i,s in enumerate(selection)]))
    write(out/'probe_runs.json',{'runs':results})
    raise SystemExit(0 if all(r['returncode']==0 for r in results) else 1)
