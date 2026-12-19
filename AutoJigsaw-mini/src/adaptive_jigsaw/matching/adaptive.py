"""Independent scoring backends; original Zolver remains the control."""
from contextlib import contextmanager
import importlib
import math
import time
from pathlib import Path
import numpy as np
from adaptive_jigsaw.common import read_json
from adaptive_jigsaw.features.color import color_distance, rotate_points

def tag_input_edges(puzzle):
    for piece in puzzle.pieces_:
        centers = np.asarray([(e.shape[0]+e.shape[-1])/2 for e in piece.edges_])
        center = centers.mean(axis=0)
        for edge, middle in zip(piece.edges_, centers):
            dx,dy = middle-center
            side = (1 if dx>0 else 3) if abs(dx)>abs(dy) else (2 if dy>0 else 0)
            edge.input_owner = int(piece.source_id)
            edge.input_side = side

def gate_features(a, b):
    return np.asarray([np.linalg.norm(a[:2]-b[:2])/100, abs(a[0]-b[0])/100,
        abs(a[1]-b[1])/100, (a[2]+b[2])/200, abs(a[2]-b[2])/100,
        abs(a[3]-b[3])/max(a[3],b[3],1), abs(a[4]-b[4]), max(a[5],b[5])],dtype=np.float32)

def predict_weights(x, checkpoint):
    x=(x-np.asarray(checkpoint['mean']))/np.asarray(checkpoint['std'])
    for index,layer in enumerate(checkpoint['layers']):
        x=x@np.asarray(layer['weight']).T+np.asarray(layer['bias'])
        if index < len(checkpoint['layers'])-1: x=np.maximum(x,0)
    x=x-x.max(axis=-1,keepdims=True)
    x=np.exp(x)
    return x/x.sum(axis=-1,keepdims=True)


def upright_policy(puzzle):
    """Known-upright ablation: input geometry only, never target coordinates."""
    enums=importlib.import_module('Puzzle.Enums')
    edge_class=importlib.import_module('Puzzle.Edge').Edge
    directions=[enums.Directions.N,enums.Directions.E,enums.Directions.S,enums.Directions.W]
    for piece in puzzle.pieces_:
        if len({edge.input_side for edge in piece.edges_})!=4:
            raise ValueError('Input edge sides are ambiguous; upright prior not applicable')
        for edge in piece.edges_: edge.direction=directions[edge.input_side]
    starts=[p for p in puzzle.border_pieces if
            p.edge_in_direction(enums.Directions.S).type==enums.TypeEdge.BORDER and
            p.edge_in_direction(enums.Directions.W).type==enums.TypeEdge.BORDER]
    if not starts: raise ValueError('No geometrically detected bottom-left corner')
    puzzle.border_pieces=[starts[0]]+[p for p in puzzle.border_pieces if p is not starts[0]]
    original=edge_class.is_compatible
    def compatible(a,b):
        return (original(a,b) and (a.input_side-b.input_side)%4==2
                and a.direction==directions[a.input_side] and b.direction==directions[b.input_side])
    edge_class.is_compatible=compatible
    return lambda: setattr(edge_class,'is_compatible',original)

@contextmanager
def scoring_backend(puzzle, module, options, runtime):
    mode=options.get('score_mode','original')
    stats={'mode':mode,'score_calls':0,'color_cache_misses':0,'neighbor_queries':0}
    if mode=='original':
        yield stats
        return
    if mode not in ('fast','fixed','adaptive'):
        raise ValueError('Unknown score_mode')
    distance=importlib.import_module('Puzzle.Distance')
    utils=importlib.import_module('Puzzle.utils')
    original=(distance.get_colors,distance.euclidean_distance,module.stick_pieces,
              module.is_neighbor,module.generated_edge_compute)
    cache,descriptors,weights,records={},{},{},{}
    edges=[e for p in puzzle.pieces_ for e in p.edges_]
    edge_ids={id(e):i for i,e in enumerate(edges)}
    tag_input_edges(puzzle)
    restore_policy = upright_policy(puzzle) if options.get("known_upright", False) else lambda: None
    stats["known_upright"] = bool(options.get("known_upright", False))
    checkpoint=read_json(options['checkpoint']) if mode=='adaptive' else None
    if checkpoint is not None and checkpoint.get('feature_version') not in ('lab-shape-v1','lab-shape-query-v1'):
        raise ValueError('Checkpoint feature version differs from the scoring features')
    if checkpoint is not None and checkpoint.get('cost_version','native-ab-v1')!=options.get('cost_version','native-ab-v1'):
        raise ValueError('Checkpoint costs differ from the selected frontend/color representation')
    if checkpoint is not None and checkpoint['feature_version']=='lab-shape-query-v1' and not options.get('pair_table'):
        raise ValueError('Query gate needs the complete input candidate table; use scripts/solve_puzzle.py')
    table, query_vectors = {}, {}
    if options.get('pair_table'):
        from adaptive_jigsaw.models.query_gate import context_features
        values=np.load(options['pair_table'])
        by_query={}
        for ident,cost,x in zip(values['identities'],values['costs'],values['x']):
            a,sa,b,sb=map(int,ident)
            table[(a,sa,b,sb)]=(cost,x)
            table[(b,sb,a,sa)]=(cost,x)
            by_query.setdefault((a,sa),[]).append((cost,x))
            by_query.setdefault((b,sb),[]).append((cost,x))
        for key,rows in by_query.items():
            query_vectors[key]=context_features(np.asarray([r[0] for r in rows]),np.asarray([r[1] for r in rows]))
    def get_colors(e):
        key=id(e)
        if key not in cache:
            if options.get('keep_luminance',False):
                cache[key]=np.asarray([distance.rgb2lab(*distance.hsl2rgb(*col),drop_l=False) for col in e.color],dtype=np.float64)
            else:
                cache[key]=np.asarray(original[0](e),dtype=np.float64)
            stats['color_cache_misses']+=1
        return cache[key]
    def descriptor(e):
        key=id(e)
        if key not in descriptors:
            colors=get_colors(e)
            length=float(np.linalg.norm(e.shape[-1]-e.shape[0]))
            perimeter=float(np.linalg.norm(np.diff(e.shape,axis=0),axis=1).sum())
            descriptors[key]=np.asarray([colors[:,1].mean(),colors[:,2].mean(),
                colors[:,1:].std(axis=0).mean(),length,min(perimeter/max(length,1)-1,2),
                float(e.type.name=='UNDEFINED')])
        return descriptors[key]
    # Descriptor geometry is frozen before Zolver temporarily moves any piece.
    for e in edges: descriptor(e)
    geometry={}
    if options.get('shape_audit'):
        from adaptive_jigsaw.features.shape import canonical_curve,continuous_costs
        geometry={id(e):canonical_curve(e.shape) for e in edges}
    occupied_key,occupied=None,set()
    def is_neighbor(c1,c2,connected):
        nonlocal occupied_key,occupied
        stats['neighbor_queries']+=1
        key=(id(connected),len(connected))
        if key!=occupied_key:
            occupied_key=key;occupied={c[0] for c in connected}
        return c1 not in occupied and ((c1[0]==c2[0] and abs(c1[1]-c2[1])==1)
                                  or (c1[1]==c2[1] and abs(c1[0]-c2[0])==1))
    def stick(block,piece,edge,final_stick=False):
        translation=np.subtract(block.shape[0],edge.shape[-1])
        v1=np.subtract(block.shape[0],block.shape[-1])
        v2=np.subtract(edge.shape[0],edge.shape[-1])
        angle=utils.angle_between((v1[0],v1[1],0),(-v2[0],-v2[1],0))
        for current in piece.edges_: current.shape+=translation
        for current in piece.edges_: rotate_points(current.shape,-angle,block.shape[0][0],block.shape[0][1])
    def scorer(a,b):
        stats['score_calls']+=1
        if table and mode in ('fixed','adaptive'):
            cost,x=table[(a.input_owner,a.input_side,b.input_owner,b.input_side)]
            if mode=='fixed': alpha=options.get('color_weight',.5)
            else:
                query=(b.input_owner,b.input_side)
                if checkpoint['feature_version']=='lab-shape-query-v1':
                    key=('query',)+query
                    if key not in weights: weights[key]=float(predict_weights(query_vectors[query][None,:],checkpoint)[0,0])
                else:
                    key=(min(edge_ids[id(a)],edge_ids[id(b)]),max(edge_ids[id(a)],edge_ids[id(b)]))
                    if key not in weights: weights[key]=float(predict_weights(x[None,:],checkpoint)[0,0])
                alpha=weights[key]
            return float(alpha*cost[0]+(1-alpha)*cost[1])
        legacy=original[4](a,b)
        if mode=='fast' and not options.get('capture_pairs'): return legacy
        ca,cb=get_colors(a),get_colors(b)
        color=min(color_distance(ca,cb),color_distance(ca,cb[::-1]))/max(len(ca),len(cb))/100
        shapevalue,distvalue=distance.dist_edge(a.shape[0],a.shape[-1],b.shape[0],b.shape[-1])
        shape=.8*float(distance.diff_match_edges2(np.asarray(a.shape),np.asarray(b.shape)))+.2*min(shapevalue/max(distvalue,1),1)
        key=(min(edge_ids[id(a)],edge_ids[id(b)]),max(edge_ids[id(a)],edge_ids[id(b)]))
        x=gate_features(descriptors[id(a)],descriptors[id(b)])
        if options.get('capture_pairs') and key not in records:
            row=(x,[color,shape],[a.input_owner,a.input_side,b.input_owner,b.input_side],legacy)
            if options.get('shape_audit'):
                ga,la=geometry[id(a)];gb,lb=geometry[id(b)]
                row=row+(continuous_costs(ga,gb,la,lb),)
            records[key]=row
        if mode=='fast': return legacy
        if mode=='fixed': alpha=options.get('color_weight',.5)
        else:
            if key not in weights: weights[key]=float(predict_weights(x[None,:],checkpoint)[0,0])
            alpha=weights[key]
        return float(alpha*color+(1-alpha)*shape)
    distance.get_colors=get_colors
    distance.euclidean_distance=color_distance
    module.stick_pieces=stick
    module.is_neighbor=is_neighbor
    module.generated_edge_compute=scorer
    started=time.perf_counter()
    stats['keep_luminance']=bool(options.get('keep_luminance',False))
    try:
        if options.get('capture_all_pairs'):
            for i, a in enumerate(edges):
                for b in edges[i+1:]:
                    if a.input_owner == b.input_owner or not a.is_compatible(b): continue
                    piece = puzzle.edge_to_piece[b]
                    saved = [e.shape.copy() for e in piece.edges_]
                    stick(a, piece, b)
                    scorer(a, b)
                    for e, shape in zip(piece.edges_, saved): e.shape = shape
            stats['candidate_enumeration_seconds'] = time.perf_counter()-started
        yield stats
    finally:
        stats['backend_seconds']=time.perf_counter()-started
        if weights:
            values=list(weights.values());stats['mean_color_weight']=float(np.mean(values));stats['std_color_weight']=float(np.std(values))
        if records:
            rows=list(records.values())
            np.savez_compressed(Path(runtime)/'pairs.npz',x=np.asarray([r[0] for r in rows]),
                costs=np.asarray([r[1] for r in rows],dtype=np.float32),
                identities=np.asarray([r[2] for r in rows],dtype=np.int32),legacy=np.asarray([r[3] for r in rows]),
                **({'shape_continuous':np.asarray([r[4] for r in rows],dtype=np.float64)} if options.get('shape_audit') else {}))
            stats['captured_pairs']=len(rows)
        if geometry:
            np.savez_compressed(Path(runtime)/'geometry.npz',
                identities=np.asarray([[e.input_owner,e.input_side,e.type.value] for e in edges]),
                curves=np.asarray([geometry[id(e)][0] for e in edges]),
                lengths=np.asarray([geometry[id(e)][1] for e in edges]))
        distance.get_colors,distance.euclidean_distance,module.stick_pieces,module.is_neighbor,module.generated_edge_compute=original
        restore_policy()
