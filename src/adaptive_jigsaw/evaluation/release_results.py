"""Export compact, portable evidence without modifying frozen run artifacts."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
from .mismatch import ROOT, read, digest


def write(path, value):
    """Write canonical LF text so recorded hashes survive Git checkouts."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8", newline="\n")


def portable(value, root=ROOT):
    """Replace this checkout's absolute paths in values and mapping keys."""
    if isinstance(value, str):
        prefix = str(root.resolve())
        for variant in (prefix, prefix.replace('\\','/'), prefix.replace('\\','\\\\')):
            value = value.replace(variant+'\\', '').replace(variant+'/', '')
            value = value.replace(variant, '.')
        if value.startswith(('runs\\','data\\','configs\\','src\\','scripts\\','tests\\')):
            value=value.replace('\\','/')
        return value
    if isinstance(value,list):return [portable(v,root) for v in value]
    if isinstance(value,dict):return {portable(k,root):portable(v,root) for k,v in value.items()}
    return value


def export(suite:Path, analysis:Path, destination:Path):
    state=read(suite/'state.json')
    assert state['status']=='complete'
    destination.mkdir(parents=True,exist_ok=False)
    sources={}
    def source(path):
        sources[path.relative_to(ROOT).as_posix()]=digest(path)
    def save_json(original,target,value=None):
        source(original);write(target,portable(read(original) if value is None else value))
    def copy(original,target):
        source(original);shutil.copyfile(original,target)
    for grid,entry in state['grids'].items():
        run=Path(entry['run_dir']); target=destination/f'{grid}x{grid}';target.mkdir()
        summary=read(run/'summary.json');verification=read(run/'verification.json')
        assert verification['audit_passed'] and verification['audited_records']==summary['sample_count']==500
        rows=read(run/'per_sample.json')['samples']
        compact=[]
        for r in rows:
            compact.append({k:r[k] for k in ('sample_id','dataset','status','correct_positions','correct_directed_adjacencies','exact_positions','valid_layout','sample_seconds','error')} | {
                'layout_error_kinds':sorted({e['kind'] for e in r['layout_errors']}),
                'source_run':Path(r['run_dir']).name if r.get('run_dir') else None})
        assert len(compact)==500 and sum(r['correct_positions'] for r in compact)==summary['correct_positions']
        assert sum(r['correct_directed_adjacencies'] for r in compact)==summary['correct_directed_adjacencies']
        save_json(run/'summary.json',target/'summary.json')
        save_json(run/'verification.json',target/'verification.json')
        save_json(run/'per_sample.json',target/'per_sample.json',{'samples':compact,'note':'Compact release export; full records remain in the original local run.'})
        save_json(run/'nonexact_samples.json',target/'nonexact_samples.json',{'samples':[r for r in compact if not r['exact_positions']]})
        for name in ('representative_reconstructions.png','incorrect_reconstructions.png'):
            copy(run/name,target/name)
        if grid=='16':
            timeout=next(r for r in rows if r['status']=='timeout')
            timed=Path(timeout['run_dir'])
            save_json(timed/'result.json',target/'timeout_result.json')
            log=timed/'solver.log';source(log)
            (target/'timeout_log_excerpt.txt').write_text('Last 100 lines; full log SHA256 is recorded in provenance.json.\n'+portable('\n'.join(log.read_text(encoding='utf-8').splitlines()[-100:])),encoding='utf-8',newline='\n')
    save_json(suite/'state.json',destination/'suite_state.json')
    diag=destination/'mismatch';diag.mkdir()
    for name in ('summary.json','probe_selection.json','edge_rank_details.json','first_error_scores.json','shape_resolution.json','strategy_probes.json','probe_runs.json','verification.json'):
        save_json(analysis/name,diag/name)
    for name in ('failure_breakdown.png','legal_mismatch_maps.png'):
        copy(analysis/name,diag/name)
    compact=[]
    for r in read(analysis/'all_samples.json')['samples']:
        row={k:r[k] for k in ('grid','sample_id','category','status')}
        row['source_run']=Path(r['run_dir']).name if r.get('run_dir') else None
        row['metrics']={k:r['metrics'][k] for k in ('correct_positions','true_positive_directed_adjacencies','exact_match','valid_layout')}
        if 'log' in r:
            log=r['log'];row['log_summary']={k:log[k] for k in ('placement_count','unique_coordinates','span_rows_cols','neighbor_priority_reductions')}
            row['log_summary'].update(fallback_count=len(log['fallback_calls']),duplicate_count=len(log['duplicate_placements']),first_duplicate=next(iter(log['duplicate_placements']),None))
        if 'layout' in r:row['layout']=r['layout']
        if 'edge_types' in r:row['edge_types']=r['edge_types']
        compact.append(row)
    save_json(analysis/'all_samples.json',diag/'all_samples.json',{'samples':compact,'note':'Compact diagnostic export; full log placement sequences are not included.'})
    write(destination/'provenance.json',{'schema_version':1,'source_files_sha256':sources,
          'export_note':'Original runs are unchanged. User-directory prefixes removed; paths/IDs identify source artifacts and do not imply they are included.',
          'release_files_sha256':{p.relative_to(destination).as_posix():digest(p) for p in destination.rglob('*') if p.is_file()}})
    return destination
