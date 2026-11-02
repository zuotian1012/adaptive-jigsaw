"""Post-run verification and report. Reads finalized predictions only."""
import json
from collections import Counter
from pathlib import Path
import statistics
import numpy as np
from PIL import Image, ImageDraw
from adaptive_jigsaw.batch import summarize, validate_manifest
from adaptive_jigsaw.large_batch import checked_records
from adaptive_jigsaw.data.prepare import sha256
from adaptive_jigsaw.data.sample_download import ROOT
from adaptive_jigsaw.evaluation.metrics import evaluate, load_jigshape_truth

def audit_batch(out: Path) -> dict:
    out = Path(out).resolve()
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    write = lambda p,v: p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest_path = out/'batch_manifest.json'
    regions = out/'input_regions'
    manifest = read(manifest_path)
    grid = manifest['grid_size']
    checkpoint = read(out/'checkpoint.json')
    assert read(out/'checkpoint.json')['status'] == 'complete'
    assert manifest['solver']['no_rotation'] is True
    assert manifest['solver']['alignment'] == 'mask-grid-v2'
    assert manifest['solver']['compact_pixels'] is True
    assert manifest['solver']['edge_extraction'] == 'mask-frame-v1'
    validate_manifest(manifest,ROOT/'data/raw/JigShape')
    records = checked_records(out,manifest_path,regions,checkpoint['workers'])
    assert len(records) == 500
    assert len({r['sample_id'] for r in records}) == 500
    records.sort(key=lambda r:r['sample_id'])
    summary = read(out/'summary.json')
    assert all(summary[k] == v for k,v in summarize(records,manifest['sample_ids']).items())
    assert read(out/'records.json')['records'] == records
    assert not set(manifest['sample_ids']) & set(read(ROOT/'configs/jigshape_train8.json')['sample_ids'])
    rows=[]
    independent_count=0
    for r in records:
        sid=r['sample_id']; puzzle_id=r['puzzle_id']
        candidates=[x for x in read(out/'checkpoint.json')['completed'] if Path(x['record_path']).parent.name.startswith(sid+'-')]
        assert len(candidates)==1
        folder=(out/candidates[0]['record_path']).parent
        prediction=read(folder/'predictions.json')
        assert prediction['method']=='zolver_fixed_orientation_mask_frame_v1'
        if r.get('run_dir'):
            env=read(Path(r['run_dir'])/'environment.json')
            assert env['edge_extraction']=='mask-frame-v1'
        if r.get('frame_edge_audit'):
            assert r['frame_edge_audit']==read(Path(r['run_dir'])/'frame_edge_audit.json')
            assert r['frame_edge_audit']['all_frame_edges_verified']
            assert r['frame_edge_audit']['max_endpoint_distance_pixels'] <= 2**0.5+1e-9
            assert r['frame_edge_audit']['undefined_edges']==0
        truth_path=ROOT/'data/raw/JigShape'/puzzle_id/'ground_truth.json'
        truth=load_jigshape_truth(truth_path,puzzle_id)
        assert r['metrics']['provenance']['ground_truth_sha256']==sha256(truth_path)
        assert r['metrics']['provenance']['predictions_sha256']==sha256(folder/'predictions.json')
        result=evaluate(prediction,truth)
        assert result['strict']==r['metrics']['strict']
        score=result['strict']; wrong=[]
        if r['status']=='ok':
            assert r['translation_audit_passed']
            assert r['frame_edge_audit']['all_frame_edges_verified']
            assert all(p['rotation_quarters']==0 for p in prediction['pieces'])
            assert all(read(Path(r['run_dir'])/'result.json')['scoring_references_are_original'].values())
            if (len(prediction['pieces']) == grid*grid and len({p['piece_id'] for p in prediction['pieces']}) == grid*grid and len({(p['row'],p['col']) for p in prediction['pieces']}) == grid*grid):
                target=read(truth_path)['id_to_position']
                places={p['piece_id']:[p['row'],p['col']] for p in prediction['pieces']}
                wrong=[k for k,v in places.items() if v!=target[k]]
                correct=len(places)-len(wrong)
                adjacency=0
                for a,(ar,ac) in places.items():
                    for b,(br,bc) in places.items():
                        dr,dc=br-ar,bc-ac
                        if abs(dr)+abs(dc)==1:
                            adjacency += target[b][0]-target[a][0]==dr and target[b][1]-target[a][1]==dc
                assert correct==score['correct_positions']
                assert adjacency==score['true_positive_directed_adjacencies']
                independent_count+=1
        else:
            assert score['correct_positions']==0 and score['true_positive_directed_adjacencies']==0
        error=(prediction.get('error') or r.get('error') or '').strip().splitlines()
        rows.append({'sample_id':sid,'dataset':read(truth_path)['dataset'],'status':r['status'],
            'correct_positions':score['correct_positions'],'correct_directed_adjacencies':score['true_positive_directed_adjacencies'],
            'exact_positions':score['exact_match'],'valid_layout':score['valid_layout'],'layout_errors':score['errors'],
            'misplaced_piece_ids':wrong,'error':error[-1] if error else None,
            'sample_seconds':r['sample_total_seconds'],'run_dir':r.get('run_dir'),'record_path':str(folder/'record.json')})
    groups={name:summarize([r for r in records if r['sample_id'].split('_')[0]==name],
                         [r['sample_id'] for r in records if r['sample_id'].split('_')[0]==name])
            for name in ('DIV2K','DIV8K','Unsplash')}
    times=[r['solver_timing_seconds']['total'] for r in records if r['status']=='ok']
    analysis={'audit_passed':True,'audited_records':500,'independently_counted_predictions':independent_count,
              'groups':groups,'correct_position_histogram':dict(Counter(r['correct_positions'] for r in rows)),
              'failure_reasons':dict(Counter(r['error'] for r in rows if r['status']!='ok')),
              'completed_invalid_layouts':[r['sample_id'] for r in rows if r['status']=='ok' and not r['valid_layout']],
              'successful_solver_seconds':{'count':len(times),'median':statistics.median(times) if times else None,'p95':float(np.percentile(times,95)) if times else None},
              'wall_seconds':read(out/'checkpoint.json')['elapsed_current_session_seconds'],
              'frame_edge_audits_passed':sum(bool(r.get('frame_edge_audit',{}).get('all_frame_edges_verified')) for r in records),
              'failure_stages':dict(Counter(r.get('worker_result',{}).get('stage','preprocess') for r in records if r['status']!='ok'))}
    assert summary['expected_pieces'] == 500*grid*grid
    assert summary['expected_directed_adjacencies'] == 500*4*grid*(grid-1)
    write(out/'verification.json',analysis)
    write(out/'per_sample.json',{'samples':rows})
    write(out/'nonexact_samples.json',{'samples':[r for r in rows if not r['exact_positions']]})

    def gallery(selected,filename,title):
        width,height=380,435
        canvas=Image.new('RGB',(width*4,40+height*((len(selected)+3)//4)),'white')
        draw=ImageDraw.Draw(canvas); draw.text((12,10),title,fill='black')
        for i,row in enumerate(selected):
            x=(i%4)*width; y=40+(i//4)*height
            draw.text((x+7,y),row['sample_id'],fill='black')
            draw.text((x+7,y+17),f"{row['status']} | position {row['correct_positions']}/{grid*grid} | adj {row['correct_directed_adjacencies']}/{4*grid*(grid-1)}",fill='black')
            directory=Path(row['run_dir']) if row['run_dir'] else None
            path=directory/'reconstruction.png' if directory else Path('missing')
            if not path.exists():
                intermediate=directory/'reconstruction_before.png' if directory else Path('missing')
                if intermediate.exists():
                    path=intermediate
                    draw.text((x+7,y+34),'FAILED: intermediate solver output',fill='red')
                else:
                    path=ROOT/f'data/raw/JigShape/train/grid_{grid}x{grid}'/row['sample_id']/'layout.png'
                    draw.text((x+7,y+34),'FAILED before output: showing input',fill='red')
            pic=Image.open(path).convert('RGB'); pic.thumbnail((width-12,height-60))
            canvas.paste(pic,(x+(width-pic.width)//2,y+55))
        canvas.save(out/filename)
    gallery([rows[i] for i in np.linspace(0,499,12,dtype=int)],'representative_reconstructions.png','12 evenly spaced samples; failures show intermediate output if available, otherwise input')
    wrong=sorted([r for r in rows if r['status']=='ok' and not r['exact_positions']],key=lambda r:(r['correct_positions'],r['sample_id']))[:12]
    if wrong: gallery(wrong,'incorrect_reconstructions.png','Lowest position scores among completed outputs; diagnostic selection')
    assert summary['expected_pieces'] == 500*grid*grid
    assert summary['expected_directed_adjacencies'] == 500*4*grid*(grid-1)
    return {'summary':summary,'verification':analysis}
