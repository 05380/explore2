#!/usr/bin/env python3
"""Finish saved epoch6 fixed evaluations after a separate geometry audit.

No training, checkpoint promotion, reward changes or budget extension. Original
failed reports remain immutable. Only post-flight clearance evaluation changes.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, value):
    tmp = p.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def module(name, p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def prepare(original, old_review, out):
    old_protocol=json.loads((original/'protocol.json').read_text());base=Path(old_protocol['source_root'])
    manifest=json.loads((old_review/'frozen_sources.json').read_text())
    if not all(sha(base/k)==v for k,v in manifest.items()):raise ValueError('original frozen source changed')
    frozen=out/'frozen/training';frozen.parent.mkdir(exist_ok=True)
    shutil.copytree(base,frozen,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    changed=['training/racer_rmappo/candidate_ppo.py','training/racer_rmappo/scene_clearance.py',
        'training/scripts/audit_epoch_clearance_recovery.py','training/scripts/run_epoch_geometry_followup.py']
    for rel in changed:shutil.copy2(ROOT/rel,frozen/rel)
    differences=[k for k,v in manifest.items() if sha(frozen/k)!=v]
    if differences != ['training/racer_rmappo/candidate_ppo.py']:
        raise ValueError('unexpected change to original experiment')
    save(out/'frozen_sources.json',{str(p.relative_to(frozen)):sha(p) for p in frozen.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')})
    save(out/'protocol.json',dict(old_protocol,source_root=str(frozen),original_source_root=str(base),
        original_pilot=str(original),original_review=str(old_review),scope=__doc__,
        changed_original_sources=differences,added_sources=[x for x in changed if x not in manifest],
        new_training_samples=0,evaluation_budget=3*120,clearance_requirement_m=1.,
        audit_protocol='primitive_surface_vehicle_sphere_v1'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original-pilot','original-review','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    original=a.original_pilot.resolve();old=a.original_review.resolve();out=a.output.resolve()
    if not (out/'protocol.json').exists():prepare(original,old,out)
    if a.prepare_only:return
    if (out/'status.json').exists():raise ValueError('do not rerun started evaluation queue')
    protocol=json.loads((out/'protocol.json').read_text());frozen=Path(protocol['source_root'])
    if not all(sha(frozen/k)==v for k,v in json.loads((out/'frozen_sources.json').read_text()).items()):raise ValueError('frozen source changed')
    old_driver=module('epoch_base',frozen/'training/scripts/run_residual_epoch_review.py')
    classifier=module('planning_failure_classifier',old/'complete_layouts_driver.py')

    class Followup(old_driver.Review):
        def evaluate(self,name,seed,variant,checkpoint,stage):
            try:result=super().evaluate(name,seed,variant,checkpoint,stage)
            except RuntimeError:
                directory=self.out/name
                execution=json.loads((self.out/(name+'_execution.json')).read_text())
                if execution!=dict(exit_code=2,native_shutdown_returned=True):raise
                try:self.run([sys.executable,str(self.frozen/'training/scripts/audit_candidate_evaluation.py'),str(directory),
                    '--source-root',str(self.frozen),'--checkpoint',str(checkpoint)],name+'_audit','auditing')
                except RuntimeError:
                    if json.loads((self.out/(name+'_audit_execution.json')).read_text())['exit_code']!=2:raise
                report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
                progress=json.loads((directory/'curriculum_progress_audit.json').read_text())
                if gate['report_sha256']!=sha(directory/'report.json') or not classifier.reviewed_planning_failure(report,gate,execution,progress):raise
                summary=report['comparison_summary'];completion=report['task_completion_checks'][-1]
                result=dict(case=name,seed=seed,variant=variant,passed=False,evidence_valid=True,reviewed_planning_failure=True,
                    **execution,complete=False,classified_cells=completion['observed_classified_cells'],decisions=summary['decisions'],
                    summary=summary,initial_observation_sha256=summary['initial_observation_sha256'],report_sha256=sha(directory/'report.json'),
                    checkpoint_sha256=sha(checkpoint),failure='NO_SAFE_BRAKE')
            result['directory']=str(self.out/name)
            return result

    run=Followup(out)
    run.publish(stage='awaiting_original_data_audit',new_training_samples=0,experimental_samples_saved=6144)
    try:
        while not (original/'epochs6/segment_000/vector_ppo_audit.json').exists():
            if (out/'STOP_AFTER_CASE').exists():raise InterruptedError('stop requested')
            auditor=json.loads((out/'epochs6_original_audit_launch.json').read_text());os.kill(auditor['pid'],0)
            time.sleep(10)
        run.run([sys.executable,str(frozen/'training/scripts/audit_epoch_clearance_recovery.py'),
            '--original',str(original),'--geometry-directory',str(out),'--source-root',protocol['original_source_root'],
            '--output',str(out/'clearance_recovery_audit.json')],'clearance_recovery','auditing')
        supplement=json.loads((out/'clearance_recovery_audit.json').read_text())
        if not supplement['passed']:raise ValueError('geometry supplement failed')
        prior=json.loads((original/'status.json').read_text())
        reused=[]
        for row in prior['evaluation_results']:
            directory=original/row['case'];gate=json.loads((directory/'evaluation_gate.json').read_text())
            if not gate['passed'] or gate['report_sha256']!=sha(directory/'report.json') or row['report_sha256']!=gate['report_sha256']:
                raise ValueError('stale previous fixed evaluation')
            reused.append(dict(row,directory=str(directory)))
        if {x['case'] for x in reused}!={f'epochs4_seed{s}_eval' for s in (17,41,73)}:raise ValueError('missing epoch4 evaluations')
        run.state['evaluation_results']=reused
        run.publish(stage='geometry_verified',clearance_supplement_passed=True)
        checkpoint=original/'epochs6/segment_000/checkpoint_4.pt'
        if sha(checkpoint)!=supplement['arms'][1]['checkpoint_sha256']:raise ValueError('saved model changed')
        for seed in (17,41,73):
            run.state['evaluation_results'].append(run.evaluate(f'epochs6_seed{seed}_eval',seed,'residual',checkpoint,'evaluating_saved_epoch6'))
            run.publish()
        import numpy as np
        paired={}
        for world in range(4):
            with np.load(original/f'epochs4/segment_000/env_{world}/training_rollout.npz') as x, np.load(original/f'epochs6/segment_000/env_{world}/training_rollout.npz') as y:
                paired[f'world_{world}']=all(np.array_equal(x[k][:192],y[k][:192]) for k in ('candidates','ego','map_patch','task_map','present','action_mask','action','reward'))
        parent_hashes=[json.loads((original/f'epochs{e}/segment_000/report.json').read_text())['initial_parameter_sha256'] for e in (4,6)]
        identical=len(set(parent_hashes))==1
        save(out/'comparison.json',dict(protocol=protocol,training=supplement['arms'],fixed_evaluations=run.state['evaluation_results'],
            first_batch_checks=paired,identical_initial_models=identical,comparable=identical and all(paired.values()),
            production_promoted=False,automatically_selected_winner=None,clearance_supplement_sha256=sha(out/'clearance_recovery_audit.json')))
        run.publish(stage='comparison_complete',comparable=identical and all(paired.values()),active_native_jobs=False)
    except BaseException:
        run.publish(stage='review_required',error=traceback.format_exc(),active_native_jobs=False);raise


if __name__=='__main__':main()
