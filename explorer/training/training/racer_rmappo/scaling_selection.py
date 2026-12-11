"""Evidence gates for choosing collection width and explicit learner resizing."""
import copy
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose_world_count(cases):
    """Predeclared engineering thresholds, not a statistical optimum claim."""
    four,eight=({c['num_envs']:c for c in cases}[n] for n in (4,8))
    if any(not c['passed'] or not c['full_episode_successor_audit'] or c['samples']!=1536 or c['updates']!=2 for c in (four,eight)):
        raise ValueError('complete audited equal-budget scaling cases required')
    if any(c['wall_s']<=0 for c in (four,eight)):raise ValueError('positive runtime required')
    rate=lambda c,key:c.get(key,0)/c['wall_s']
    fraction=lambda c,key:c.get(key,0)/c['samples']
    checks=dict(throughput_at_least_15_percent_faster=rate(eight,'samples')>=1.15*rate(four,'samples'),
        late_sample_fraction_retained=fraction(eight,'late_samples_after_60s')>=.8*fraction(four,'late_samples_after_60s'),
        selectable_pose_throughput_retained=rate(eight,'pose_choice_samples')>=rate(four,'pose_choice_samples'),
        peer_unused_allowance_not_materially_worse=fraction(eight,'unused_peer_episode_allowance_s')<=fraction(four,'unused_peer_episode_allowance_s')+.05,
        sampled_gpu_with_headroom=eight.get('sampled_gpu_peak_mib') is not None and eight['sampled_gpu_peak_mib']<=20000)
    return dict(worlds=8 if all(checks.values()) else 4,checks=checks,
        throughput_ratio=rate(eight,'samples')/rate(four,'samples'),
        scope='Conservative one-trial engineering choice; preserve later-episode and pose-choice sampling.')


def validate_scaling_evidence(directory,checkpoint):
    directory=Path(directory);status=json.loads((directory/'status.json').read_text())
    if status['stage']!='comparison_complete' or status['active_native_jobs']:
        raise ValueError('scaling experiment must complete first')
    comparison=json.loads((directory/'comparison.json').read_text())
    if not comparison['passed'] or not all(comparison['checks'].values()):raise ValueError('scaling comparison failed')
    hashes={str(directory/'comparison.json'):sha(directory/'comparison.json')};parent=sha(checkpoint)
    for case in comparison['cases']:
        name=case['case']
        if name not in ('world4_steps192','world8_steps96'):raise ValueError('unexpected scaling case')
        root=directory/name;report_path=root/'report.json';report=json.loads(report_path.read_text())
        audit=json.loads((root/'vector_ppo_audit.json').read_text());execution=json.loads((root/'execution.json').read_text())
        if (case['report_sha256']!=sha(report_path) or audit['report_sha256']!=sha(report_path) or
                not report['passed'] or not audit['passed'] or not audit['timeout_successor_tensor_replay'] or
                execution['exit_code']!=0 or not execution['native_shutdown_returned']):
            raise ValueError('scaling native audit is missing, failed or stale')
        if report['scaling_benchmark']['parent_sha256']!=parent or case['parent_sha256']!=parent:
            raise ValueError('scaling parent checkpoint mismatch')
        if (case['num_envs']!=report['num_envs'] or case['samples']!=report['metrics']['samples'] or
                case['updates']!=len(report['updates']) or case['wall_s']!=report['metrics']['wall_s'] or
                case['initial_parameter_sha256']!=report['initial_parameter_sha256']):
            raise ValueError('scaling summary does not match native report')
        for name in ('report.json','vector_ppo_audit.json','execution.json'):hashes[str(root/name)]=sha(root/name)
    if len({c['initial_parameter_sha256'] for c in comparison['cases']})!=1:raise ValueError('different initial models')
    return choose_world_count(comparison['cases']),hashes


def review_completed_checkpoint(checkpoint):
    """Reuse a matching completed-segment audit; never promote benchmark weights."""
    import torch
    checkpoint=Path(checkpoint).resolve();directory=checkpoint.parent
    report_path=directory/'report.json';report=json.loads(report_path.read_text())
    audit_path=directory/'vector_ppo_audit.json';audit=json.loads(audit_path.read_text())
    execution=json.loads((directory/'execution.json').read_text())
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    native=saved.get('native_vector_state',{});contract=native.get('contract',{})
    if (not report['passed'] or not audit['passed'] or audit['report_sha256']!=sha(report_path) or
            execution['exit_code']!=0 or not execution['native_shutdown_returned']):
        raise ValueError('clean completed parent segment required')
    if native.get('version')!='native_vector_learner_v1' or contract.get('scaling_benchmark') or contract.get('epoch_benchmark') or contract.get('diagnostic_fault_injection'):
        raise ValueError('production learner checkpoint required')
    if (checkpoint.name!=f"checkpoint_{len(report['updates'])}.pt" or
            saved['train_steps']!=report['initial_train_steps']+audit['total_samples'] or saved['train_steps']%768):
        raise ValueError('parent checkpoint is not the audited final update')
    return dict(passed=True,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),saved_train_steps=saved['train_steps'],
        source_full_audit=str(audit_path),source_full_audit_sha256=sha(audit_path),
        scope='Completed native segment and independent audit; fresh physics on continuation')


def resize_learner(checkpoint,worlds,output,selection,evidence):
    """Explicitly change only collection width, preserving model/Adam/RNG/count.

    This is not physics restoration. The original four-world lineage remains
    recorded; no benchmark-trained model is promoted into production.
    """
    import torch
    checkpoint=Path(checkpoint);output=Path(output)
    if worlds!=8 or selection.get('worlds')!=8 or not selection.get('checks') or not all(selection['checks'].values()):
        raise ValueError('passed eight-world selection required')
    if not evidence or any(sha(path)!=digest for path,digest in evidence.items()):raise ValueError('scaling evidence changed')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    contract=saved['native_vector_state']['contract']
    if contract.get('scaling_benchmark') or contract.get('epoch_benchmark') or contract.get('diagnostic_fault_injection') or contract['num_envs']!=4:
        raise ValueError('only a production four-world learner can be resized')
    if contract['task_config']['candidate_ppo']['rollout_steps']!=768:raise ValueError('keep aggregate rollout size 768')
    saved=copy.deepcopy(saved);saved['native_vector_state']['contract']['num_envs']=8
    saved['parallel_resize']=dict(source_checkpoint=str(checkpoint.resolve()),source_sha256=sha(checkpoint),
        previous_worlds=4,new_worlds=8,train_steps_unchanged=saved['train_steps'],selection=selection,evidence_sha256=evidence,
        scope='Only collector world count changed; fresh physics/maps; model, Adam and RNG unchanged.')
    if output.exists():raise FileExistsError(output)
    temporary=output.with_suffix('.partial');torch.save(saved,temporary);temporary.replace(output)
    return dict(passed=True,checkpoint=str(output.resolve()),checkpoint_sha256=sha(output),saved_train_steps=saved['train_steps'],
        source_checkpoint=str(checkpoint.resolve()),parallel_resize=saved['parallel_resize'])
