"""Bounded research experiment: observe, select backend, solve, independently evaluate."""
import copy
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
from adaptive_jigsaw.common import read_json,write_json,sample_key,fingerprint
from adaptive_jigsaw.config import project_path
from adaptive_jigsaw.pipeline import native_subprocess,preflight,code_hashes,environment_info
from adaptive_jigsaw.data.prepare import prepare_sample
from adaptive_jigsaw.data.download import HubClient
from adaptive_jigsaw.data.jigshape import load_ground_truth
from adaptive_jigsaw.evaluation.metrics import evaluate
from adaptive_jigsaw.models.weight_net import labeled_pairs,merge_pairs,train_gate,ranking_metrics

class AdaptiveJigsawAgent:
    """Use input features for adaptation; targets are available only to train/evaluate."""
    def __init__(self,config,examples,budget_minutes=35,continuation=False):
        self.config=copy.deepcopy(config);self.config['solver']['extraction_workers']=4
        self.root=Path(examples).resolve();self.output=self.root/'experiments';self.output.mkdir(exist_ok=True)
        if (self.output/'ablation.json').exists() and not continuation:
            raise FileExistsError('Experiment exists; choose a clean example directory or an explicit continuation stage')
        self.runtime=self.output/'_runtime';self.runtime.mkdir(exist_ok=True)
        self.deadline=time.monotonic()+budget_minutes*60
        self.base=read_json(self.root/'summary.json')
        if self.base['stage']!='completed': raise ValueError('Finish original controls first')
        self.report={'stage':'running','source_hashes':code_hashes(),'environment':environment_info(),
                     'upstream':preflight(config)['commit'],'records':[], 'training_ids':[], 'heldout_ids':[]}
        if continuation:
            self.report=read_json(self.output/'ablation.json')
            self.report['policy_source_hashes']=code_hashes()
            self.report['stage']='running'
        self.prepared={};self.pairs={}
        self.save()
    def save(self): write_json(self.output/'ablation.json',self.report)
    def folder(self,sample): return self.root/(f"{sample['grid_size']}x{sample['grid_size']}" if sample['split']=='train' else f"validation{sample['grid_size']}x{sample['grid_size']}")
    def run(self,sample,mode,capture=False,profile=False,known_upright=False):
        left=self.deadline-time.monotonic()
        if left<60: return None
        name=f"{sample['split']}_{sample['grid_size']}_{mode}"+('_profile' if profile else '')+('_upright' if known_upright else '')
        folder=self.folder(sample);work=self.runtime/name;work.mkdir(exist_ok=True)
        identity=(sample['split'],sample['grid_size'])
        if identity not in self.prepared:
            prepared=self.runtime/(name+'_prepared')
            prepare_sample(folder/'layout.png',prepared,sample['grid_size'],self.config['preprocessing'],self.base['seed'])
            self.prepared[identity]=prepared
        prepared=self.prepared[identity]
        config=copy.deepcopy(self.config)
        config['solver'].update(score_mode=mode,capture_pairs=capture,profile=profile,known_upright=known_upright,
                                timeout_seconds=max(30,min(int(left-10),900)))
        if mode=='adaptive': config['solver']['checkpoint']=str(project_path('checkpoints/adaptive_gate.json'))
        self.report['current']={'sample':sample,'mode':mode,'profile':profile};self.save()
        print('Running',name,flush=True)
        result=native_subprocess(config,prepared,work,self.runtime/'cache')
        truth=load_ground_truth(folder/'ground_truth.json',sample['grid_size'])
        rotations={ident:info['restore_rotation_quarters'] for ident,info in read_json(prepared/'augmentation.json').items()}
        result['metrics']=evaluate(result.get('pieces',[]),truth,rotations,execution_ok=result['status']=='ok')
        result.update(sample=sample,mode=mode,name=name,known_upright=known_upright)
        if sample['split']=='train':
            control=read_json(folder/'result.json')
            def signature(record): return sorted((p['piece_id'],p['row'],p['col'],p['rotation_quarters']) for p in record.get('pieces',[]))
            result['layout_equal_to_original']=signature(result)==signature(control)
            result['control_timing']=control['timing_seconds']
        pair_path=work/'runtime/pairs.npz'
        if pair_path.exists(): self.pairs[(sample['split'],sample['grid_size'])]=labeled_pairs(pair_path,truth,len(self.pairs))
        if result.get('profile'):
            (self.output/'profile.txt').write_text(result.pop('profile'),encoding='utf-8')
        if result.get('error'):
            log=(work/'solver.log').read_text(encoding='utf-8',errors='replace') if (work/'solver.log').exists() else ''
            result['solver_log_tail']=log[-5000:]
        self.report['records'].append(result);self.save()
        print('Recorded',name,result['status'],'solve',result.get('timing_seconds',{}).get('solve'),'PA',result['metrics']['pa'],flush=True)
        return result
    def experiment(self):
        samples=self.base['samples']
        try:
            # One profile, then identical inputs under the independent accelerated backend.
            self.run(samples[1],'original',profile=True)
            for sample in samples: self.run(sample,'fast',capture=sample['grid_size']!=16)
            # A genuinely held-out official validation image; no tuning on its results.
            data=self.config['data'];client=HubClient(data['repo_id'],data['download_retries'],data['download_timeout_seconds'])
            index=client.json(client.url(data['revision'],'split_index.json'))
            import random
            ident=random.Random(20261101).choice(sorted(index['splits']['validation']))
            validation={'puzzle_id':ident,'split':'validation','grid_size':4}
            folder=self.folder(validation);folder.mkdir(exist_ok=True)
            for name in ('layout.png','ground_truth.json'):
                client.download(data['revision'],sample_key(validation)+'/'+name,folder/name)
            self.run(validation,'fast',capture=True)
            train=merge_pairs([self.pairs[('train',4)],self.pairs[('train',8)]])
            valid=self.pairs[('validation',4)]
            np.savez_compressed(self.output/'train_pairs.npz',**train)
            np.savez_compressed(self.output/'validation_pairs.npz',**valid)
            train_ids=[sample['puzzle_id'] for sample in samples[:2]]
            checkpoint=train_gate(train,project_path('checkpoints/adaptive_gate.json'),train_ids)
            self.report.update(training_ids=train_ids,heldout_ids=[validation['puzzle_id'],samples[2]['puzzle_id'],samples[3]['puzzle_id']],
                training={k:v for k,v in checkpoint.items() if k not in ('layers','mean','std')},
                validation_ranking=ranking_metrics(valid,checkpoint),
                holdout12_ranking=ranking_metrics(self.pairs[('train',12)],checkpoint))
            self.save()
            for sample in [validation,samples[0],samples[1],samples[2]]:
                self.run(sample,'fixed');self.run(sample,'adaptive')
            if self.deadline-time.monotonic()>240:
                self.run(samples[3],'adaptive')
            self.report.update(stage='completed',current=None)
        except Exception:
            self.report.update(stage='failed',error=traceback.format_exc())
            print(self.report['error'],flush=True)
            raise
        finally:
            self.save()
            resolved=self.runtime.resolve()
            if resolved.parent==self.output and not self.runtime.is_symlink(): shutil.rmtree(resolved)
        return self.report

    def policy_experiment(self):
        try:
            validation_id=self.report['heldout_ids'][0]
            validation={'puzzle_id':validation_id,'split':'validation','grid_size':4}
            for sample in [validation]+self.base['samples'][:3]:
                for mode in ('fast','fixed','adaptive'):
                    self.run(sample,mode,known_upright=True)
            if self.deadline-time.monotonic()>180:
                self.run(self.base['samples'][3],'adaptive',known_upright=True)
            self.report.update(stage='completed',current=None)
        except Exception:
            self.report.update(stage='failed',error=traceback.format_exc())
            raise
        finally:
            self.save()
            resolved=self.runtime.resolve()
            if resolved.parent==self.output and not self.runtime.is_symlink(): shutil.rmtree(resolved)
        return self.report

    def extra_checks(self):
        """Complete the pose-prior ablation and assess one larger official holdout."""
        try:
            self.run(self.base['samples'][3],'fast',known_upright=True)
            ident=self.report['heldout_ids'][0]
            sample={'puzzle_id':ident,'split':'validation','grid_size':8}
            folder=self.folder(sample);folder.mkdir(exist_ok=True)
            data=self.config['data'];client=HubClient(data['repo_id'],data['download_retries'],data['download_timeout_seconds'])
            for name in ('layout.png','ground_truth.json'):
                client.download(data['revision'],sample_key(sample)+'/'+name,folder/name)
            self.run(sample,'fast',capture=True)
            checkpoint=read_json(project_path('checkpoints/adaptive_gate.json'))
            if ('validation',8) not in self.pairs:
                self.report['validation8_ranking']={'available':False,'reason':'native extraction failed before candidate scoring'}
                self.report['skipped_variants']=[{'sample':sample,'mode':mode,'known_upright':upright,
                    'reason':'shared native extraction failure'} for mode,upright in
                    [('fixed',False),('adaptive',False),('fast',True),('fixed',True),('adaptive',True)]]
                self.report.update(stage='completed_with_failures',current=None)
                return self.report
            self.report['validation8_ranking']=ranking_metrics(self.pairs[('validation',8)],checkpoint)
            for mode in ('fixed','adaptive'): self.run(sample,mode)
            for mode in ('fast','fixed','adaptive'): self.run(sample,mode,known_upright=True)
            self.report.update(stage='completed',current=None)
        except Exception:
            self.report.update(stage='failed',error=traceback.format_exc())
            raise
        finally:
            self.save()
            resolved=self.runtime.resolve()
            if resolved.parent==self.output and not self.runtime.is_symlink(): shutil.rmtree(resolved)
        return self.report


def diagnose_layout(pieces,grid):
    """Deployment-time structural feedback; no targets or accuracy values."""
    expected={str(i) for i in range(grid*grid)}
    ids=[p['piece_id'] for p in pieces]
    coordinates=[(p['row'],p['col']) for p in pieces]
    height=max((p[0] for p in coordinates),default=0)-min((p[0] for p in coordinates),default=0)+1
    width=max((p[1] for p in coordinates),default=0)-min((p[1] for p in coordinates),default=0)+1
    missing=len(expected-set(ids));duplicate_ids=len(ids)-len(set(ids))
    duplicate_positions=len(coordinates)-len(set(coordinates))
    penalty=missing+duplicate_ids+duplicate_positions+max(height-grid,0)+max(width-grid,0)
    consistent=(len(ids)==grid*grid and set(ids)==expected and penalty==0)
    return {'position_layout_consistent':consistent,'structural_penalty':penalty,
            'height':height,'width':width,'missing_ids':missing,'duplicate_ids':duplicate_ids,
            'duplicate_positions':duplicate_positions,
            'unknown_geometric_rotations':sum(p.get('rotation_quarters') is None for p in pieces)}

def choose_without_targets(records):
    """Prefer a valid inexpensive backend; retry candidate selection uses structure only."""
    available=[r for r in records if r['status']=='ok']
    if not available: return None
    def priority(record):
        check=diagnose_layout(record.get('pieces',[]),record['sample']['grid_size'])
        return (check['position_layout_consistent'],-check['structural_penalty'],record['mode']=='fast')
    chosen=max(available,key=priority)
    return {'record':chosen['name'],'reason':'known input pose; structural consistency; fast backend wins ties',
            'diagnostics':diagnose_layout(chosen.get('pieces',[]),chosen['sample']['grid_size'])}
