#!/usr/bin/env python3
"""Matched Isaac reward comparison, with common physical and legacy reward metrics."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_feedback_ablation import summarize
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest


def legacy_reward(t,weights):
    return ((weights['assigned_weight']*t['assigned_new_sensor_voxels']+weights['shared_weight']*t['new_sensor_voxels'])/500.
            -.02*t['elapsed_s']-.02*t['path_length_m']-.1*t['switched']-.2*t['planner_failed']
            -.2*(t['safety_overrides']>0)-10*t['terminated'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);root=p.parse_args().root
    cases={'baseline_train':None,'progress_train':None,
           'initial_room':root/'baseline_train/initial_policy.pt','initial_heldout':root/'baseline_train/initial_policy.pt',
           'baseline_heldout':root/'baseline_train/candidate_policy.pt','progress_heldout':root/'progress_train/candidate_policy.pt'}
    results={};reports={}
    for name,checkpoint in cases.items():
        directory=root/name
        if not (directory/'report.json').exists() or not (directory/'curriculum_progress_audit.json').exists():continue
        r=json.loads((directory/'report.json').read_text());reports[name]=r
        progress=json.loads((directory/'curriculum_progress_audit.json').read_text());assert progress['passed']
        reward=json.loads((directory/'measured_reward_audit.json').read_text());assert reward['passed']
        result=summarize(directory,checkpoint)
        weights=r['task_config']['region_tasks']['reward'];ts=[t for t in r['transitions'] if t['phase']=='eval']
        result.update(common_legacy_return=sum(legacy_reward(t,weights) for t in ts),
                      wait_actions=sum(t['requested']=='WAIT' for t in ts),
                      voluntary_wait_abandonments=sum(g['phase']=='eval' and g['status']=='WAIT' for g in r['goals']),
                      reward_version=r['task_config'].get('exploration_reward',{}).get('version','legacy_region_v1'),
                      episode_progress=progress['episodes'],
                      audited_new_pose_completions=sum(g['phase']=='eval' and g['observed'] and all(g['checks'].values()) for g in progress['new_cell_goals']),
                      audited_new_cell_completions=sum(e['verified_new_cell_goals_completed'] for e in progress['episodes'] if e['phase']=='eval'),
                      audited_unique_new_cell_arrivals=sum(e['unique_new_cells_at_completed_goals'] for e in progress['episodes'] if e['phase']=='eval'))
        if 'training' in result:
            train=[t for t in r['transitions'] if t['phase']=='train'];eps=[e for e in progress['episodes'] if e['phase']=='train']
            result['training'].update(common_legacy_return=sum(legacy_reward(t,weights) for t in train),
                own_return=sum(t['reward'] for t in train),progress_bonus=sum(t['reward_components'].get('connected_progress',0) for t in train),
                wait_actions=sum(t['requested']=='WAIT' for t in train),voluntary_wait_abandonments=sum(g['phase']=='train' and g['status']=='WAIT' for g in r['goals']),
                wait_abandonment_cost=sum(t['reward_components'].get('voluntary_wait_abandonment',0) for t in train),
                opening_episodes=sum(e['first_certified_connected_cells']>0 for e in eps),episodes=len(eps),
                new_pose_completions=sum(g['phase']=='train' and g['observed'] and all(g['checks'].values()) for g in progress['new_cell_goals']),
                new_cell_completions=sum(e['verified_new_cell_goals_completed'] for e in eps),
                wall_s=r['training_summary']['wall_s'])
            with np.load(directory/'training_rollout.npz') as saved:
                pose_options=saved['action_mask'][:,:64].sum(axis=1)
                result['training'].update(target_choice_opportunities=int((pose_options>1).sum()),
                    steps_without_pose_choice=int((pose_options==0).sum()))
        results[name]=result
    complete=len(results)==len(cases)
    pairs={};prefix={}
    if complete:
        # Reward is the only task difference. Observations/physics/candidates and
        # all PPO hyperparameters match, including the longer episode horizon.
        a=reports['baseline_train'];b=reports['progress_train'];bt=dict(b['task_config']);bt.pop('exploration_reward')
        assert a['task_config']==bt and a['config']==b['config'] and a['vehicle']==b['vehicle']
        assert a['initial_model_sha256']==b['initial_model_sha256']
        for name in ('baseline_train','progress_train'):
            assert results[name]['training']['steps']==1024 and results[name]['training']['updates']==16
            model,meta=load_checkpoint(root/name/'initial_policy.pt');assert parameter_digest(model)==a['initial_model_sha256']
        with np.load(root/'baseline_train/training_rollout.npz') as aa,np.load(root/'progress_train/training_rollout.npz') as bb:
            prefix={k:np.array_equal(aa[k][:64],bb[k][:64]) for k in ('candidates','ego','map_patch','task_map','present','action_mask','action','logp','value','next_value','batch_id','episode_id')}
            assert all(prefix.values()),'first unchanged-policy rollout differed beyond rewards'
        for room,names in [('room',('initial_room','baseline_train','progress_train')),('heldout',('initial_heldout','baseline_heldout','progress_heldout'))]:
            initial,base,new=(results[n] for n in names);assert all(r['eval_steps']==96 for r in (initial,base,new))
            metrics=('new_sensor_voxels','assigned_new_sensor_voxels','first_certified_connected_cells',
                     'audited_new_pose_completions','audited_unique_new_cell_arrivals','common_legacy_return','actual_goal_starts','wait_actions')
            pairs[room]=dict(progress_minus_baseline={k:new[k]-base[k] for k in metrics},
                             progress_minus_initial={k:new[k]-initial[k] for k in metrics},baseline_minus_initial={k:base[k]-initial[k] for k in metrics})
        assert results['initial_room']['checkpoint_parameter_sha256']==results['initial_heldout']['checkpoint_parameter_sha256']==a['initial_model_sha256']
        for arm in ('baseline','progress'):
            assert results[arm+'_train']['checkpoint_parameter_sha256']==results[arm+'_heldout']['checkpoint_parameter_sha256']
    result=dict(scope=__doc__,complete=complete,cases=results,matched_eval_deltas=pairs,first_rollout_exact_except_reward=prefix,
                seed=7,training_steps_per_arm=1024,episode_steps=96,one_training_room=True,
                heldout='predeclared room shift +0.3 m X / -0.2 m Y',no_statistical_generalization_claim=True,
                requires_separate_out_of_launch_and_forest_validation=True,swarm_success_demonstrated=False)
    output=root/('reward_pair_summary.json' if complete else 'reward_pair_summary_partial.json')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=complete,finished_cases=list(results),matched_eval_deltas=pairs),indent=2))


if __name__=='__main__':main()
