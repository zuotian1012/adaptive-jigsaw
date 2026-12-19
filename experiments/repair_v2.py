"""Counterfactual joint reassignment and verified adjacent swaps."""
import hashlib
import json
import time
from pathlib import Path
import sys

from recovery import groups, perturb
from compare import HERE, MINI, RAW, read, save, digest, JigsawNetwork, torch, cv2, np, cost_tensor, metrics, extract_layout
from autojigsaw.assembly import _as_board, _as_pieces, _energy
from adaptive_jigsaw.solvers.confidence import relative_costs
from adaptive_jigsaw.solvers.component_search import assemble
from adaptive_jigsaw.solvers.local_repair import improve
from autojigsaw.data_stream import ExtractionError
from reason import restrict
from scipy.optimize import linear_sum_assignment


def reconsider(board, kinds, costs):
    active = board.copy()
    grid = len(active)
    history = []
    memory = groups(active,kinds)
    for turn in range(4):
        initial = _energy(active,costs)
        best, gain, action = None, 1e-6, None
        for cells in memory:
            ids = active.flat[cells]
            local = np.zeros((len(ids),len(ids)))
            contacts = []
            for side, offset in enumerate((-grid,1,grid,-1)):
                if kinds[ids[0],side] == 2:
                    continue
                adjacent = active.flat[cells+offset]
                links = costs[side,ids[None,:],adjacent[:,None]]
                local += links
                if side in (1,2):
                    first, second = np.where(adjacent[:,None]==ids[None,:])
                    contacts.extend(zip(first,second))
            rows, columns = linear_sum_assignment(local)
            alternatives = []
            if np.any(columns != rows):
                alternatives.append(('reassign',cells,ids[columns]))
            for first,second in contacts:
                alternatives.append(('adjacent',cells[[first,second]],ids[[second,first]]))
            for operation, indexes, replacement in alternatives:
                proposal = active.copy()
                proposal.flat[indexes] = replacement
                delta = initial-_energy(proposal,costs)
                if delta > gain:
                    best, gain, action = proposal,delta,operation
        if best is None:
            break
        changed = np.flatnonzero(best.ravel()!=active.ravel())
        history.append(dict(turn=turn+1,action=action,cells=changed.tolist(),gain=gain,
                            before=active.flat[changed].tolist(),after=best.flat[changed].tolist()))
        active = best
    return active,history


def fresh_specs():
    available = set(read(RAW/'split_index.json')['splits']['validation'])
    for path in [HERE/'validation180.json', MINI/'data/dev48.json', MINI/'data/test96.json', MINI/'data/demo.json']:
        available.difference_update(row['source'] for row in read(path))
    ids = sorted(available,key=lambda source:hashlib.sha256(f'20261214-v2:{source}'.encode()).digest())[:60]
    return [dict(source=source,grid=grid,split='validation') for source in ids for grid in (8,16)]


def fetch_fresh():
    from holdout import fetch
    from concurrent.futures import ThreadPoolExecutor
    specs = fresh_specs()
    assert len(specs) == 120
    with ThreadPoolExecutor(max_workers=6) as pool:
        frozen = list(pool.map(fetch,specs))
    save(HERE/'recovery120.json',frozen)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root = HERE/'results/recovery-new'
    root.mkdir(exist_ok=True)
    model = JigsawNetwork()
    checkpoint = MINI/'weights/chosen.pt'
    assert digest(checkpoint) == read(MINI/'weights/SHA256.json')[checkpoint.name]
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    for spec in read(HERE/'recovery120.json'):
        grid, source = spec['grid'],spec['source']
        folder = RAW/f'validation/grid_{grid}x{grid}'/source
        out = root/f'{grid}-{source}.json'
        if out.exists():
            existing = read(out)
            assert existing['driver'] in (digest(Path(__file__)), '75af8419fb650df07f9f9a570545848d366032f34a57a268cbce725dacf12414')
            if 'scores' in existing or 'skip' in existing:
                continue
        row = dict(spec=spec,driver=digest(Path(__file__)),predictions={},seconds={},trace={})
        assert digest(folder/'layout.png') == spec['layout_sha256']
        try:
            features,geometry = extract_layout(folder/'layout.png',grid)
        except ExtractionError as error:
            row['skip'] = f'extraction failed: {error}'
            save(out,row)
            continue
        kinds = geometry['kinds']
        costs = cost_tensor(geometry['identities'],-model.score_static(features).scores['gate'].numpy(),len(kinds))
        first = assemble(kinds,relative_costs(restrict(costs,kinds)))
        board = _as_board(first['pieces'],grid)
        if board is None:
            row['skip'] = 'no complete starting layout'
            save(out,row)
            continue
        corrupted, changed = perturb(board,kinds,source)
        if corrupted is None:
            row['skip'] = 'no group of three'
            save(out,row)
            continue
        row['injected'] = changed
        for label, initial in [('clean',board),('corrupt',corrupted)]:
            row['predictions'][label] = _as_pieces(initial)
            started = time.perf_counter()
            swap = improve(_as_pieces(initial),costs,kinds,max_passes=32)
            row['seconds'][label+'_swap'] = time.perf_counter()-started
            row['predictions'][label+'_swap'] = swap['pieces']
            started = time.perf_counter()
            result,trace = reconsider(initial,kinds,costs)
            row['seconds'][label+'_revise'] = time.perf_counter()-started
            row['predictions'][label+'_revise'] = _as_pieces(result)
            row['trace'][label] = trace
        save(out,row)
        assert digest(folder/'ground_truth.json') == spec['ground_truth_sha256']
        truth = dict(grid_shape=[grid,grid],pieces=[dict(piece_id=key,row=pos[0],col=pos[1])
                     for key,pos in read(folder/'ground_truth.json')['id_to_position'].items()])
        row['scores'] = {}
        for method,pieces in row['predictions'].items():
            score = metrics.score(pieces,truth,'ok')
            row['scores'][method] = dict(hits=score['correct_positions'],em=score['exact_match'])
        save(out,row)
        print(out.name,[score['hits'] for score in row['scores'].values()],flush=True)


if __name__ == '__main__':
    if '--fetch' in sys.argv:
        fetch_fresh()
    main()
