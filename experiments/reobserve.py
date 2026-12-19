"""Revisit the silhouette when a search has no consistent geometric explanation."""
import argparse
from functools import lru_cache
from pathlib import Path
import time

from compare import (HERE, MINI, RAW, read, save, digest, JigsawNetwork, torch, np, cv2,
                     cost_tensor, inputs, metrics, deliberate)
from autojigsaw.data_stream import _candidate_data, patches
from autojigsaw.assembly import _as_board, _as_pieces
from adaptive_jigsaw.features.reliable_seam import extract
from scipy.optimize import linear_sum_assignment
from PIL import Image


def cells(path, grid):
    image = np.asarray(Image.open(path).convert('RGB'))
    step, rem = divmod(image.shape[1]-12,grid)
    if rem or image.shape[0]!=image.shape[1]+20 or step<=128:
        raise ValueError('Unsupported JigShape display geometry')
    edge = (step-128)//2
    mask = np.any(image[:grid*step,:grid*step]!=image[0,0],axis=2)
    tiles = mask.reshape(grid,step,grid,step).transpose(0,2,1,3).reshape(-1,step,step)
    zones = np.stack([np.rot90(tiles,side,axes=(1,2))[:,:2*edge,edge+24:edge+104]
                      for side in range(4)],axis=1)
    origin = np.indices((grid,grid))[::-1].reshape(2,-1).T*step+edge
    return image,zones,origin


@lru_cache(None)
def templates(grid):
    path = RAW/f'train/grid_{grid}x{grid}/DIV2K_0018/layout.png'
    _,zones,origin = cells(path,grid)
    geo = extract(path,grid)
    shapes = geo['curves']-origin[:,None,None,:]
    masks,curves = [],[]
    for side in range(4):
        masks.append([])
        curves.append([])
        for kind in range(3):
            selected = geo['kinds'][:,side]==kind
            assert selected.any()
            masks[-1].append(np.median(zones[selected,side],axis=0)>.5)
            curves[-1].append(np.median(shapes[selected,side],axis=0))
    return np.array(masks),np.array(curves)


def infer_types(zones, masks, grid):
    n = grid**2
    evidence = np.empty((n,4,3))
    for kind in range(3):
        silhouette = masks[:,kind]
        evidence[:,:,kind] = (5*(zones & ~silhouette).sum((2,3)) + (~zones & silhouette).sum((2,3)))
    kinds = evidence.argmin(2)
    before = kinds.copy()
    for side in (0,1):
        other = side+2
        costs = np.vstack([evidence[:,side],evidence[:,other]])
        slots = np.full((2*n,2*n),np.inf)
        slots[:,:n-grid] = costs[:,0,None]
        slots[:,n-grid:2*(n-grid)] = costs[:,1,None]
        slots[:n,2*(n-grid):2*n-grid] = costs[:n,2,None]
        slots[n:,2*n-grid:] = costs[n:,2,None]
        _,columns = linear_sum_assignment(slots)
        kinds[:,[side,other]] = np.minimum(columns//(n-grid),2).reshape(2,n).T
    return kinds,np.argwhere(kinds!=before).tolist()


def reconstruct(path,grid):
    masks,curves = templates(grid)
    image,zones,origin = cells(path,grid)
    kinds,changes = infer_types(zones,masks,grid)
    xy = curves[np.arange(4),kinds]+origin[:,None,None,:]
    tangent = np.gradient(xy,axis=2)
    tangent /= np.maximum(1e-6,np.linalg.norm(tangent,axis=3,keepdims=True))
    normal = np.stack([-tangent[...,1],tangent[...,0]],axis=-1)
    maps = xy+1.5*normal
    rgb = cv2.remap(image,maps[...,0].reshape(-1,64).astype('float32'),
                    maps[...,1].reshape(-1,64).astype('float32'),cv2.INTER_LINEAR)
    geom = dict(kinds=kinds,curves=xy,strips=rgb.reshape(-1,4,1,64,3).astype('float32')/255)
    geom['x'],geom['identities'] = _candidate_data(geom)
    return patches(path,geom),geom,changes


def infer(model,path,grid,initial):
    start = time.perf_counter()
    previous = initial['predictions']['controller']
    action = initial.get('trace',{}).get('actions',['error'])[-1]
    output = dict(prediction=previous,trigger=action,extra_seconds=0.)
    if action not in ('no_legal_board','error') and _as_board(previous['pieces'],grid) is not None:
        return output
    features,geom,changed = reconstruct(path,grid)
    values = -model.score_static(features).scores['gate'].numpy()
    table = cost_tensor(geom['identities'],values,grid**2)
    _,new,trace = deliberate(geom,values,table)
    board = _as_board(new['pieces'],grid)
    output.update(trace=trace,constrained_edges=changed,extra_seconds=time.perf_counter()-start)
    if board is not None and trace['actions'][-1]!='no_legal_board':
        output['prediction'] = dict(status='ok',pieces=_as_pieces(board))
    return output


def score(row,folder):
    spec = row['spec']
    grid = spec['grid']
    data = read(folder/'ground_truth.json')
    assert (data['instance_id'],data['grid_size']) == (spec['source'],grid)
    truth = dict(grid_shape=[grid,grid],pieces=[dict(piece_id=k,row=xy[0],col=xy[1])
                 for k,xy in data['id_to_position'].items()])
    pred = row['prediction']
    result = metrics.score(pred['pieces'],truth,pred['status'])
    return dict(hits=result['correct_positions'],em=result['exact_match'],valid=result['valid_layout'])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(41017)
    prior = HERE/'results/comparison'
    out = HERE/'results/reobserve'
    out.mkdir(exist_ok=True)
    checkpoint = MINI/'weights/chosen.pt'
    config = dict(previous=read(prior/'settings.json'),driver=digest(Path(__file__)),
                  templates={str(g):digest(RAW/f'train/grid_{g}x{g}/DIV2K_0018/layout.png') for g in (4,8,16)})
    assert config['previous']['checkpoint']==digest(checkpoint)
    if (out/'settings.json').exists():
        assert read(out/'settings.json')==config
    save(out/'settings.json',config)
    model = JigsawNetwork()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['network_state'])
    model.eval()
    for spec in inputs():
        grid,source,split = spec['grid'],spec['source'],spec['split']
        name = f'{split}-{grid}-{source}.json'
        target = out/name
        if target.exists() and 'scores' in read(target):
            continue
        deadline = time.monotonic()+3600
        while not (prior/name).exists() or 'scores' not in (initial:=read(prior/name)):
            if not args.follow:
                return
            if time.monotonic()>deadline:
                raise TimeoutError(name)
            time.sleep(10)
        assert initial['spec']==spec
        folder = RAW/split/f'grid_{grid}x{grid}'/source
        if target.exists():
            row = read(target)
        else:
            row = infer(model,folder/'layout.png',grid,initial)
            row['spec'] = spec
            save(target,row)
        row['scores'] = dict(reobserve=score(row,folder))
        save(target,row)
        if 'trace' in row:
            print(name,initial['scores']['controller'],row['scores'],row['trace']['actions'],flush=True)


if __name__=='__main__':
    main()
