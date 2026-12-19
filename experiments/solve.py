"""Run the frozen selective policy without loading a target or any evaluation record."""
import argparse
from pathlib import Path
import time

from compare import (MINI, torch, cv2, extract_layout, JigsawNetwork, digest, read, save,
                     cost_tensor, deliberate)
from autojigsaw.data_stream import ExtractionError
from autojigsaw.assembly import _as_board
from reobserve import infer


@torch.inference_mode()
def solve(layout,grid):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    checkpoint = MINI/'weights/chosen.pt'
    assert digest(checkpoint)==read(MINI/'weights/SHA256.json')[checkpoint.name]
    model = JigsawNetwork()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    start = time.perf_counter()
    try:
        observation,geometry = extract_layout(layout,grid)
        values = -model.score_static(observation).scores['gate'].numpy()
        table = cost_tensor(geometry['identities'],values,grid**2)
        fast,initial,trace = deliberate(geometry,values,table)
    except (ExtractionError,ValueError,IndexError,KeyError,RuntimeError) as error:
        fast = initial = dict(status='solve_failed',pieces=[])
        trace = dict(actions=['error'],error=str(error))
    record = dict(predictions={'controller':initial},trace=trace)
    revision = infer(model,layout,grid,record)
    answer = revision.pop('prediction')
    elapsed = time.perf_counter()-start
    board = _as_board(answer['pieces'],grid)
    return dict(layout_sha256=digest(layout),grid=grid,seconds=elapsed,initial_trace=trace,
                revision=revision,quick=fast['pieces'],initial=initial['pieces'],
                complete=board is not None and answer['status']=='ok',
                board=board.tolist() if board is not None else None,pieces=answer['pieces'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('layout',type=Path)
    parser.add_argument('grid',type=int,choices=(4,8,16))
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result = solve(args.layout,args.grid)
    save(args.output,result)
    print('initial',result['initial_trace']['actions'])
    print('revisit',result['revision'].get('trace',{}).get('actions',[]))
    print('complete',result['complete'],'seconds',round(result['seconds'],3))
    for row in result['board'] or []:
        print(' '.join(f'{piece:3}' for piece in row))


if __name__=='__main__':
    main()
