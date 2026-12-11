#!/usr/bin/env python3
"""Audit saved on-policy samples against native decisions/fusion and source bytes."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np


def audit(directory):
    report=json.loads((directory/'report.json').read_text())
    execution=json.loads((directory/'execution.json').read_text()) if (directory/'execution.json').exists() else None
    samples=np.load(directory/'training_rollout.npz',allow_pickle=False)
    transitions=report['transitions'];train=[t for t in transitions if t['phase']=='train']
    decisions=[d for d in report['decisions'] if d['phase']=='train'];checks={}
    checks['rollout_length_matches_native']=len(samples['action'])==len(train)==len(decisions)
    checks['saved_actions_match_native']=np.array_equal(samples['action'],[t['action'] for t in train])
    checks['saved_batches_match_native']=np.array_equal(samples['batch_id'],[t['batch_id'] for t in train])
    checks['saved_epochs_match_native']=np.array_equal(samples['episode_id'],[t['episode_id'] for t in train])
    checks['saved_masks_match_native']=np.array_equal(samples['action_mask'],[d['action_mask'] for d in decisions])
    checks['selected_actions_were_valid']=all(samples['action_mask'][i,int(a)] for i,a in enumerate(samples['action']))
    checks['no_fake_padded_actions']=not np.any(samples['action_mask'][:,:64]&~samples['present'])
    checks['stored_scalars_match_native']=all(np.allclose(samples[key],[t[field] for t in train],rtol=0,atol=1e-7)
        for key,field in [('reward','reward'),('elapsed','elapsed_s'),('terminated','terminated'),('truncated','truncated')])
    checks['finite_training_tensors']=all(np.isfinite(samples[k]).all() for k in samples.files if samples[k].dtype.kind not in 'US')
    checks['actual_pose_selected']=any(d['requested']=='POSE' for d in decisions)
    goal_plans=[p for p in report['plans'] if p['kind']=='GOAL']
    selected={(d['batch']['episode_id'],d['batch']['slots'][d['selected_index']]['candidate_id'])
        for d in report['decisions'] if d['requested']=='POSE'}
    checks['planner_only_received_policy_choices']=all((p['episode_id'],p['candidate_id']) in selected for p in goal_plans)
    checks['installed_goals_end_at_selected_pose']=all(any(p['trajectory'] is not None and p['trajectory']['trajectory_id']==g['trajectory_id']
        and np.allclose(p['trajectory']['position_controls'][-1],g['pose']['position_m'],rtol=0,atol=1e-6)
        and p['certificate']['passed'] for p in goal_plans) for g in report['goals'])
    regional=report['policy'] in ('exploration_region_candidate_ppo_v2','exploration_region_outcome_ppo_v3','exploration_task_navigation_ppo_v4','exploration_task_completion_ppo_v5')
    region_ok=unique_ok=frame_match_ok=True
    if regional:
        assignments={(e['assignment']['episode_id'],e['assignment']['version']):e['assignment'] for e in report['assignments']}
        seen={e['episode_id']:{tuple(i) for i in e['ledger_initial_seen_indices']} for e in report['episodes']}
        shape=np.array(report['task_config']['region_tasks']['grid_shape'])
        block_voxels=np.array(report['task_config']['map']['shape'])//shape
        frame_credits={(f['stamp']['episode_id'],f['fusion']['revision']):f['region_credit'] for f in report['frames'] if 'region_credit' in f}
    progress_audit=None
    if report['task_config'].get('exploration_reward') is not None:
        from audit_measured_reward import audit as audit_measured_reward
        progress_audit=audit_measured_reward(directory)
        checks['independent_observed_progress_reward']=progress_audit['passed']
    reward_ok=True;fusion_ok=True
    for t in transitions:
        rows=[r for r in report['trace'] if r['episode_id']==t['episode_id'] and
              t['start_time_s']<r['time_s']<=t['end_time_s']+1e-8]
        measured=sum(r.get('fusion',{}).get('new_sensor_voxels',0) for r in rows)
        fusion_ok &= measured==t['new_sensor_voxels']
        information=measured/500
        if regional:
            task=assignments[(t['episode_id'],t['assignment_version'])];assigned_count=0
            region_ok &= t['task_ids']==task['task_ids']
            for row in rows:
                if 'fusion' not in row:continue
                credit=row['region_credit'];indices=np.asarray(credit['new_voxel_indices'],dtype=int).reshape(-1,3)
                keys={tuple(i) for i in indices}
                unique_ok &= len(keys)==len(indices) and not bool(seen[t['episode_id']]&keys)
                seen[t['episode_id']]|=keys
                ids=np.ravel_multi_index((indices//block_voxels).T,tuple(shape)) if len(indices) else np.array([],int)
                counted=int(np.isin(ids,task['task_ids']).sum());assigned_count+=counted
                region_ok &= (counted==credit['assigned_new_sensor_voxels'] and len(indices)==row['fusion']['new_sensor_voxels']
                    and credit['assignment_version']==t['assignment_version'] and len(indices)-counted==credit['outside_task_new_sensor_voxels'])
                frame_match_ok &= credit==frame_credits[(t['episode_id'],row['fusion']['revision'])]
            region_ok &= assigned_count==t['assigned_new_sensor_voxels'] and measured-assigned_count==t['outside_task_new_sensor_voxels']
            weights=report['task_config']['region_tasks']['reward']
            information=(weights['assigned_weight']*assigned_count+weights['shared_weight']*measured)/500
        expected=information-.02*t['elapsed_s']-.02*t['path_length_m']-.1*t['switched']-.2*t['planner_failed']-.2*(t['safety_overrides']>0)-10*t['terminated']
        if progress_audit is not None:expected=progress_audit['transition_rewards'][t['batch_id']]
        reward_ok &= math.isclose(t['reward'],expected,abs_tol=1e-8)
    checks['per_transition_real_sensor_accounting']=fusion_ok;checks['independent_reward_reconstruction']=reward_ok
    excluded=sum(e['initial_sensor_novelty_excluded'] for e in report['episodes'])
    checks['all_reset_initial_frames_excluded']=sum(f['fusion']['new_sensor_voxels'] for f in report['frames'])-excluded==sum(t['new_sensor_voxels'] for t in transitions)
    checks['terminal_bootstrap_zero']=np.all(samples['next_value'][samples['terminated']]==0)
    checks['evaluation_new_epoch']=all(e['episode_id'] not in set(samples['episode_id']) for e in report['episodes'] if e['phase']=='eval')
    checks['policy_versions_match_updates']=all(np.sum(samples['policy_version']==i)==u['samples'] for i,u in enumerate(report['training_updates']))
    checks['source_snapshot_matches_report']=all((directory/'source_snapshot'/name).is_file() and
        hashlib.sha256((directory/'source_snapshot'/name).read_bytes()).hexdigest()==sha for name,sha in report['source_sha256'].items())
    if regional:
        checks.update(regional_voxel_attribution=bool(region_ok),no_duplicate_credit_across_task_changes=bool(unique_ok),
            frame_trace_region_credit_matches=bool(frame_match_ok),
            saved_task_versions_match=np.array_equal(samples['assignment_version'],[t['assignment_version'] for t in train]),
            saved_regional_counts_match=np.array_equal(samples['assigned_new_sensor_voxels'],[t['assigned_new_sensor_voxels'] for t in train]))
        condition_ok=True
        for i,t in enumerate(train):
            expected=np.isin(np.arange(int(np.prod(shape))),t['task_ids']).reshape(tuple(shape))
            condition_ok &= np.array_equal(samples['task_map'][i,0],expected)
            condition_ok &= str(samples['batch_id'][i]).endswith(f':task_{t["assignment_version"]}')
        checks['frozen_task_context_matches_action']=bool(condition_ok)
        transfer_ok=True
        for event in report['assignments']:
            task=event['assignment'];ep=task['episode_id'];at=event['physics_time_s']
            prior_frames=[f for f in report['frames'] if f['stamp']['episode_id']==ep and f['stamp']['time_s']<=at+1e-8]
            count=sum(f.get('region_credit',{}).get('new_sensor_voxels',0) for f in prior_frames)
            bootstrap=next(e for e in report['episodes'] if e['episode_id']==ep)
            transfer_ok &= (event['ledger_credited_count']==count and event['map_revision']==prior_frames[-1]['fusion']['revision']
                and event['ledger_seen_count']==len(bootstrap['ledger_initial_seen_indices'])+count)
        checks['assignment_preserves_map_clock_and_ledger']=bool(transfer_ok)
        if report['task_config'].get('task_completion') is not None:
            from audit_task_completion import audit as audit_completion
            checks['observed_task_completion']=audit_completion(directory)['passed']
        else:
            checks['no_region_completion_bonus']=all(not any('completion' in k for k in t['reward_components']) for t in transitions)
        checks['diagnostic_transfer_not_claimed_as_assistance']=not report['training_summary']['assistance_verified']
    checks['native_report_passed']=report['passed']
    if execution is not None:checks['clean_native_process_exit']=execution['exit_code']==0 and execution['native_shutdown_returned']
    result=dict(schema='candidate_ppo_independent_audit_v1',passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
        train_steps=len(train),eval_steps=sum(t['phase']=='eval' for t in transitions),timeout_bootstraps=int(samples['truncated'].sum()),
        initial_sensor_voxels_excluded=excluded,scope='data consistency and recorded safety; does not establish learned exploration')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    result=audit(args.directory);(args.directory/'independent_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
