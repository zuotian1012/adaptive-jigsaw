"""Paired diagnostic on untouched and perturbed gate predictions, without truth input."""
import hashlib
from pathlib import Path
import time
from compare import HERE, MINI, RAW, read, save, digest, extract_layout, JigsawNetwork, torch, cv2, np, cost_tensor, metrics
from autojigsaw.assembly import _as_board, _as_pieces, _energy
from adaptive_jigsaw.solvers.local_repair import improve
from scipy.optimize import linear_sum_assignment


def groups(board, kinds):
    by_shape = {}
    for index, piece in enumerate(board.ravel()):
        by_shape.setdefault(tuple(kinds[piece]), []).append(index)
    return [np.array(cells) for cells in by_shape.values() if len(cells) > 1]


def perturb(board, kinds, source):
    seed = int.from_bytes(hashlib.sha256(('20261214:'+source).encode()).digest()[:8],'big')
    rng = np.random.default_rng(seed)
    pools = [cells for cells in groups(board,kinds) if len(cells) >= 3]
    if not pools:
        return None, []
    cells = rng.choice(pools[rng.integers(len(pools))],3,replace=False)
    changed = board.copy()
    changed.flat[cells] = board.flat[np.roll(cells,1)]
    return changed, cells.tolist()


def revise(board, kinds, costs):
    grid = len(board)
    active = board.copy()
    history = []
    for turn in range(4):
        best_gain, choice = 1e-6, None
        previous = _energy(active,costs)
        for cells in groups(active,kinds):
            ids = active.flat[cells]
            local = np.zeros((len(ids),len(ids)))
            for side, step in enumerate((-grid,1,grid,-1)):
                if kinds[ids[0],side] == 2:
                    continue
                nearby = active.flat[cells+step]
                local += costs[side,ids[None,:],nearby[:,None]]
            suspect = np.flatnonzero(np.diag(local)>local.min(axis=1)+1e-6)
            if not len(suspect):
                continue
            selected = np.union1d(suspect,local[suspect].argmin(axis=1))
            rows, columns = linear_sum_assignment(local[np.ix_(selected,selected)])
            proposal = active.copy()
            proposal.flat[cells[selected[rows]]] = ids[selected[columns]]
            gain = previous - _energy(proposal,costs)
            if gain > best_gain:
                best_gain, choice = gain, proposal
        if choice is None:
            break
        indices = np.flatnonzero(active.ravel()!=choice.ravel())
        history.append(dict(turn=turn+1, cells=indices.tolist(), before=active.flat[indices].tolist(),
                            after=choice.flat[indices].tolist(), gain=best_gain))
        active = choice
    return active,history


def run_case(model, record, folder):
    spec = record['spec']
    board = _as_board(record['predictions']['gate']['pieces'],spec['grid'])
    if board is None or record['predictions']['gate']['status']!='ok':
        return dict(skip='no complete starting layout')
    assert digest(folder/'layout.png') == spec['layout_sha256']
    sample, geometry = extract_layout(folder/'layout.png',spec['grid'])
    kinds = geometry['kinds']
    costs = cost_tensor(geometry['identities'],-model.score_static(sample).scores['gate'].numpy(),len(kinds))
    if not np.isfinite(_energy(board,costs)):
        return dict(skip='incompatible starting layout')
    corrupted, changed = perturb(board,kinds,spec['source'])
    if corrupted is None:
        return dict(skip='no group of three')
    predictions, traces, timings = {}, {}, {}
    for prefix, initial in [('clean',board),('corrupt',corrupted)]:
        predictions[prefix] = dict(status='ok', pieces=_as_pieces(initial))
        start = time.perf_counter()
        repaired = improve(_as_pieces(initial),costs,kinds,max_passes=32)
        timings[prefix+'_swap'] = time.perf_counter()-start
        predictions[prefix+'_swap'] = dict(status='ok',pieces=repaired['pieces'])
        start = time.perf_counter()
        revised, trace = revise(initial,kinds,costs)
        timings[prefix+'_revise'] = time.perf_counter()-start
        predictions[prefix+'_revise'] = dict(status='ok',pieces=_as_pieces(revised))
        traces[prefix] = trace
    return dict(changed=changed,predictions=predictions,trace=traces,seconds=timings)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    directory = HERE/'results/recovery'
    directory.mkdir(exist_ok=True)
    model = JigsawNetwork()
    checkpoint = MINI/'weights/chosen.pt'
    assert digest(checkpoint) == read(MINI/'weights/SHA256.json')[checkpoint.name]
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    for spec in read(HERE/'validation180.json'):
        grid, source = spec['grid'],spec['source']
        if grid == 4:
            continue
        name = f'validation-{grid}-{source}.json'
        path = HERE/'results/comparison'/name
        out = directory/name
        if out.exists() and ('scores' in read(out) or 'skip' in read(out)):
            continue
        deadline = time.monotonic()+900
        while not path.exists() or 'scores' not in read(path):
            if time.monotonic()>deadline:
                raise TimeoutError(path)
            time.sleep(5)
        folder = RAW/f'validation/grid_{grid}x{grid}'/source
        row = run_case(model,read(path),folder)
        row.update(spec=spec,driver=digest(Path(__file__)))
        save(out,row)
        if 'skip' not in row:
            answer = folder/'ground_truth.json'
            assert digest(answer) == spec['ground_truth_sha256']
            truth = dict(grid_shape=[grid,grid],pieces=[dict(piece_id=key,row=pos[0],col=pos[1])
                         for key,pos in read(answer)['id_to_position'].items()])
            row['scores'] = {}
            for method, prediction in row['predictions'].items():
                score = metrics.score(prediction['pieces'],truth,prediction['status'])
                row['scores'][method] = dict(hits=score['correct_positions'],em=score['exact_match'])
            save(out,row)
        print(name,row.get('skip') or [item['hits'] for item in row['scores'].values()],flush=True)


if __name__ == '__main__':
    main()
