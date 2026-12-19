"""Exploratory same-shape exchanges checked directly on the original pixel grid."""
from pathlib import Path
import time
from collections import Counter
from compare import HERE, RAW, read, save, np, digest
from reobserve import cells, infer_types, templates
from autojigsaw.assembly import _as_board, _as_pieces, _energy
from repair_v2 import reconsider
from check import verify

ROOT = HERE/'results'


def contacts(masks,side,kind):
    ref = masks[side,kind]
    other = masks[(side+2)%4,1-kind][::-1,::-1]
    edges = []
    for dr,dc in ((0,1),(1,0),(0,-1),(-1,0)):
        r,c = np.where(ref & np.roll(other,(-dr,-dc),axis=(0,1)))
        allowed = (r+dr>=0)&(c+dc>=0)&(r+dr<ref.shape[0])&(c+dc<ref.shape[1])
        r,c = r[allowed],c[allowed]
        edges.append(np.stack((r,c,ref.shape[0]-1-r-dr,ref.shape[1]-1-c-dc),axis=1))
    return np.concatenate(edges).T


def pixel_costs(layout,grid):
    image,zones,_ = cells(layout,grid)
    masks,_ = templates(grid)
    kinds,_ = infer_types(zones,masks,grid)
    step = (image.shape[1]-12)//grid
    edge = (step-128)//2
    n = grid**2
    tiles = image[:grid*step,:grid*step].reshape(grid,step,grid,step,3).transpose(0,2,1,3,4).reshape(n,step,step,3)
    views = [np.rot90(tiles,s,axes=(1,2))[:,:2*edge,edge+24:edge+104] for s in range(4)]
    table = np.full((4,n,n),np.inf)
    for side in (1,2):
        other = (side+2)%4
        for kind in (0,1):
            x,y = np.flatnonzero(kinds[:,side]==kind),np.flatnonzero(kinds[:,other]==1-kind)
            r,c,a,b = contacts(masks,side,kind)
            assert len(r)>40
            left = views[side][x[:,None],r,c].astype('float32')
            right = views[other][y[:,None],a,b].astype('float32')
            for start in range(0,len(x),8):
                group = slice(start,start+8)
                diff = np.abs(left[group,None]-right[None]).mean(3)
                table[side][np.ix_(x[group],y)] = np.log1p(diff).mean(2)
            table[other] = table[side].T
    for side in range(4):
        np.fill_diagonal(table[side],np.inf)
    return table,kinds


def refine(path,grid,prediction,trace):
    board = _as_board(prediction['pieces'],grid)
    if board is None or trace['actions'][-1]=='accept_optimal':
        return prediction,[],False
    table,kinds = pixel_costs(path,grid)
    if not np.isfinite(_energy(board,table)):
        return prediction,[],True
    revised,history = reconsider(board,kinds,table)
    return dict(status='ok',pieces=_as_pieces(revised)),history,True


def main():
    root = ROOT/'pixel'
    root.mkdir(exist_ok=True)
    for grid in (4,8):
        records = sorted((ROOT/'reobserve').glob(f'train-{grid}-*.json'))
        assert len(records)==500
        stats = Counter()
        for path in records:
            prev = read(path)
            initial = read(ROOT/'comparison'/path.name)
            spec = prev['spec']
            folder = RAW/f'train/grid_{grid}x{grid}'/spec['source']
            target = root/path.name
            if not target.exists():
                start = time.perf_counter()
                prediction,history,reviewed = refine(folder/'layout.png',grid,prev['prediction'],prev.get('trace',initial.get('trace',{'actions':['error']})))
                save(target,dict(spec=spec,prediction=prediction,reviewed=reviewed,history=history,
                                 driver=digest(Path(__file__)),extra_seconds=time.perf_counter()-start))
            row = read(target)
            assert row['driver']==digest(Path(__file__))
            if 'score' not in row:
                row['score'] = verify(row['prediction'],read(folder/'ground_truth.json')['id_to_position'],grid)
                save(target,row)
            before,after = prev['scores']['reobserve'],row['score']
            stats.update(dict(reviewed=row['reviewed'],changed=bool(row['history']),em=after['em'],hits=after['hits'],
                              gains=after['em'] and not before['em'],losses=before['em'] and not after['em']))
            if row['history']:
                print(path.name,before['hits'],after['hits'],flush=True)
        print(grid,dict(stats),flush=True)
        save(root/f'summary{grid}.json',dict(stats))


if __name__=='__main__':
    main()
