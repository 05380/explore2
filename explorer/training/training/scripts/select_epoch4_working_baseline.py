#!/usr/bin/env python3
"""Record a human-directed epoch-4 working baseline from audited native evidence.

This does not rewrite or promote the benchmark checkpoint. It records the exact
artifact selected for evaluation and the separate engineering/strict completion
criteria so 499/500 is never reported as strict task completion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(review, task_config, output, minimum_classified=499, closed_loop_review=None,
        stable_completion_review=None):
    review=Path(review).resolve();task_config=Path(task_config).resolve();output=Path(output).resolve()
    comparison_path=review/'comparison.json';verification_path=review/'final_verification.json'
    comparison=json.loads(comparison_path.read_text());verification=json.loads(verification_path.read_text())
    if not verification['passed'] or not all(verification['checks'].values()):
        raise ValueError('complete epoch review verification required')
    if verification['comparison_sha256']!=sha(comparison_path):
        raise ValueError('epoch comparison changed after final verification')
    arms={row['epochs']:row for row in comparison['training']}
    if set(arms)!={4,6} or not comparison['comparable'] or not comparison['identical_initial_models']:
        raise ValueError('matched epoch-4/epoch-6 comparison required')
    selected=arms[4];checkpoint=Path(selected['checkpoint']).resolve()
    if sha(checkpoint)!=selected['checkpoint_sha256']:
        raise ValueError('epoch-4 checkpoint hash mismatch')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    contract=saved.get('native_vector_state',{}).get('contract',{})
    if (saved.get('train_steps')!=23040 or saved.get('training_config',{}).get('epochs')!=4
            or contract.get('epoch_benchmark')!='epochs4vs6_residual_v1'):
        raise ValueError('expected audited epoch-4 benchmark checkpoint')
    evaluations=sorted((row for row in comparison['fixed_evaluations'] if row['case'].startswith('epochs4_')),
        key=lambda row:row['seed'])
    if [row['seed'] for row in evaluations]!=[17,41,73]:
        raise ValueError('three fixed epoch-4 evaluations required')
    checked=[]
    for row in evaluations:
        directory=Path(row['directory']).resolve();completion=json.loads((directory/'task_completion_audit.json').read_text())
        status=completion['episodes'][0]['final_status']
        valid=(row['passed'] and row['exit_code']==0 and row['native_shutdown_returned']
            and row['checkpoint_sha256']==selected['checkpoint_sha256'] and row['classified_cells']>=minimum_classified
            and status['task_cells']==500 and status['observed_classified_cells']==row['classified_cells']
            and row['summary']['entered_task'] and row['summary']['planner_rejections']==0
            and row['summary']['safety_overrides']==0)
        if not valid:raise ValueError('epoch-4 evaluation does not meet engineering acceptance')
        checked.append(dict(seed=row['seed'],directory=str(directory),report_sha256=row['report_sha256'],
            task_completion_audit_sha256=sha(directory/'task_completion_audit.json'),
            observed_classified_cells=status['observed_classified_cells'],task_cells=status['task_cells'],
            engineering_fraction=status['observed_classified_fraction'],strict_complete=status['complete'],
            entered_task=row['summary']['entered_task'],planner_rejections=row['summary']['planner_rejections'],
            safety_overrides=row['summary']['safety_overrides']))
    closed_loop_evidence={}
    next_interface_status='implemented_unit_verified_pending_native_closed_loop'
    if closed_loop_review is not None:
        closed_loop_path=Path(closed_loop_review).resolve()
        closed_loop=json.loads(closed_loop_path.read_text())
        if not closed_loop.get('passed') or not all(closed_loop.get('checks',{}).values()):
            raise ValueError('passing zero-progress cooldown closed-loop review required')
        working=closed_loop['evidence']['working_cooldown']
        working_report=json.loads((Path(working['directory'])/'report.json').read_text())
        if working_report['comparison_checkpoint']['sha256']!=sha(checkpoint):
            raise ValueError('closed-loop review does not use selected epoch-4 checkpoint')
        closed_loop_evidence=dict(closed_loop_review=str(closed_loop_path),
            closed_loop_review_sha256=sha(closed_loop_path))
        next_interface_status='native_closed_loop_verified'
    stable_completion_evidence={}
    current_contract_strict_completion=False
    map_completion_status='implemented_unit_verified_pending_native_fixed_layout_review'
    if stable_completion_review is not None:
        stable_path=Path(stable_completion_review).resolve()
        stable=json.loads(stable_path.read_text())
        if not stable.get('passed') or not all(stable.get('checks',{}).values()):
            raise ValueError('passing stable task-completion native review required')
        if len(stable.get('cases',[]))!=3 or not all(row.get('passed') for row in stable['cases']):
            raise ValueError('three passing fixed-layout completion cases required')
        for row in stable['cases']:
            new_report=json.loads((Path(row['new']['directory'])/'report.json').read_text())
            if new_report['comparison_checkpoint']['sha256']!=sha(checkpoint):
                raise ValueError('stable completion review does not use selected checkpoint')
        stable_completion_evidence=dict(stable_completion_review=str(stable_path),
            stable_completion_review_sha256=sha(stable_path))
        current_contract_strict_completion=True
        map_completion_status='native_three_fixed_layouts_verified'
    original_strict_completion=all(row['strict_complete'] for row in checked)
    result=dict(version='human_directed_working_baseline_v3',selected=True,
        role='current_engineering_baseline',algorithm='PPO',ppo_epochs=4,decision_hz=1.0,
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),train_steps=saved['train_steps'],
        selection_basis=dict(user_directed=True,minimum_classified_cells=minimum_classified,total_task_cells=500,
            engineering_threshold_fraction=minimum_classified/500.,strict_completion_requires='500/500 stable for 2.0 seconds',
            evaluations=checked),
        strict_completion_demonstrated=original_strict_completion,
        original_selection_strict_completion_demonstrated=original_strict_completion,
        strict_completion_under_current_map_contract_demonstrated=current_contract_strict_completion,
        checkpoint_mutated=False,checkpoint_contract_remains_epoch_benchmark=True,
        continuation_requires_explicit_reviewed_contract_migration=True,
        current_task_config=str(task_config),current_task_config_sha256=sha(task_config),
        next_interface=dict(view_retry='repeated_zero_progress_cooldown_v2',
            view_retry_status=next_interface_status,
            map_classification='margin_hysteresis_v1',
            task_completion='observed_task_completion_v2',
            map_and_completion_status=map_completion_status),
        evidence=dict(comparison=str(comparison_path),comparison_sha256=sha(comparison_path),
            final_verification=str(verification_path),final_verification_sha256=sha(verification_path),
            **closed_loop_evidence,**stable_completion_evidence))
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix(output.suffix+'.partial')
    temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(output)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--task-config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--minimum-classified',type=int,default=499)
    parser.add_argument('--closed-loop-review',type=Path)
    parser.add_argument('--stable-completion-review',type=Path)
    args=parser.parse_args()
    result=select(args.review,args.task_config,args.output,args.minimum_classified,args.closed_loop_review,
        args.stable_completion_review)
    print(json.dumps(dict(selected=result['selected'],ppo_epochs=result['ppo_epochs'],
        checkpoint_sha256=result['checkpoint_sha256'],strict_completion_demonstrated=result['strict_completion_demonstrated'],
        strict_completion_under_current_map_contract_demonstrated=result['strict_completion_under_current_map_contract_demonstrated'],
        next_interface=result['next_interface']),indent=2))
