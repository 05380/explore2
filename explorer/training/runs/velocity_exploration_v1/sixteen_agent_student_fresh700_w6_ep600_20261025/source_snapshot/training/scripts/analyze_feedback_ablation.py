#!/usr/bin/env python3
"""Summarize bounded v3 feedback ablation; never labels novelty as exploration success."""
import argparse,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest
from racer_rmappo.outcome_policy import SCHEMA


def summarize(directory,checkpoint=None):
    r=json.loads((directory/'report.json').read_text());mc=r['task_config']['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    phase='eval';transitions=[t for t in r['transitions'] if t['phase']==phase];goals=[g for g in r['goals'] if g['phase']==phase]
    episodes=[e for e in r['episodes'] if e['phase']==phase];assert len(episodes)==1;e=episodes[0]
    observations=[o for o in r['feedback_observations'] if o['episode_id']==e['episode_id']]
    initial=set(map(tuple,e['initial_feedback_connected_indices']))
    new_targets=[g for g in goals if spec.index(g['pose']['position_m']) not in initial]
    completed_new=[]
    for g in new_targets:
        if not g['completed']:continue
        row=min((row for row in r['trace'] if row['episode_id']==e['episode_id']),key=lambda row:abs(row['time_s']-g['end_time_s']))
        if spec.index(row['position_m'])==spec.index(g['pose']['position_m']):completed_new.append(g)
    result=dict(native_passed=r['passed'],feedback_enabled=r['task_config']['execution_feedback']['enabled'],
        eval_steps=len(transitions),new_sensor_voxels=sum(t['new_sensor_voxels'] for t in transitions),
        assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in transitions),return_sum=sum(t['reward'] for t in transitions),
        pose_actions=sum(t['requested']=='POSE' for t in transitions),actual_goal_starts=len(goals),
        goal_outcomes=dict(Counter(g['status'] for g in goals)),completed_goals=sum(g['completed'] for g in goals),
        initial_connected_cells=len(initial),final_connected_cells=observations[-1]['graph']['current_connected_cells'],
        first_certified_connected_cells=observations[-1]['graph']['episode_new_connected_cells'],
        new_certified_target_goals_started=len(new_targets),new_certified_target_goals_completed_in_cell=len(completed_new),
        longest_outside_launch_s=e['longest_outside_launch_s'],max_excursion_m=e['max_excursion_m'],path_length_m=e['path_length_m'],
        planner_failures=sum(t['planner_failed'] for t in transitions),safety_overrides=sum(t['safety_overrides'] for t in transitions),
        terminated=sum(t['terminated'] for t in transitions),run_minimum_outer_gap_m=r['metrics']['min_actual_surface_gap_lower_bound_m'],
        run_observation_latency_p95_s=r['metrics']['observation_latency_p95_s'])
    if r.get('training_summary'):
        train=[t for t in r['transitions'] if t['phase']=='train'];train_goals=[g for g in r['goals'] if g['phase']=='train']
        result['training']=dict(steps=len(train),updates=len(r['training_updates']),actual_goal_starts=len(train_goals),
            pose_actions=sum(t['requested']=='POSE' for t in train),goal_outcomes=dict(Counter(g['status'] for g in train_goals)),
            actor_head_delta_l2=[u['actor_head_delta_l2'] for u in r['training_updates']],
            maximum_behavior_logprob_error=max(u['behavior_logprob_max_error'] for u in r['training_updates']),
            mean_approx_kl=float(np.mean([u['approx_kl'] for u in r['training_updates']])),
            episode_first_certified_cells={ep['episode_id']:max(t['reachability']['episode_new_connected_cells']
                for t in train if t['episode_id']==ep['episode_id']) for ep in r['episodes'] if ep['phase']=='train'})
        checkpoint=directory/'candidate_policy.pt'
    if checkpoint:
        model,meta=load_checkpoint(checkpoint,expected_schema=SCHEMA);model.eval();torch.set_num_threads(2)
        path=directory/('evaluation_rollout.npz' if (directory/'evaluation_rollout.npz').exists() else 'comparison_observations.npz')
        with np.load(path) as data:
            inputs={k:torch.as_tensor(data[k]) for k in ('candidates','ego','map_patch','task_map','present','action_mask')}
            with torch.no_grad():dist,values=model(inputs)
            chosen=dist.probs.argmax(-1).numpy();saved=data['action'];matched=np.array_equal(chosen,saved)
            pose_rows=[i for i,t in enumerate(transitions) if t['requested']=='POSE']
            pose_probabilities=[float(dist.probs[i,int(chosen[i])]) for i in pose_rows]
        assert matched,'saved eval actions differ from loaded model'
        result.update(checkpoint_train_steps=meta['train_steps'],loaded_eval_actions_exact=True,
            selected_pose_probabilities=pose_probabilities,checkpoint_parameter_sha256=parameter_digest(model))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();root=args.root
    cases={'feedback_on':None,'feedback_off':None,'initial_on':root/'feedback_on'/'initial_policy.pt','initial_off':root/'feedback_off'/'initial_policy.pt'}
    summaries={name:summarize(root/name,checkpoint) for name,checkpoint in cases.items() if (root/name/'report.json').exists()}
    initial_models_identical=None
    if (root/'feedback_on'/'initial_policy.pt').exists() and (root/'feedback_off'/'initial_policy.pt').exists():
        a,_=load_checkpoint(root/'feedback_on'/'initial_policy.pt',expected_schema=SCHEMA)
        b,_=load_checkpoint(root/'feedback_off'/'initial_policy.pt',expected_schema=SCHEMA)
        initial_models_identical=parameter_digest(a)==parameter_digest(b)
        assert initial_models_identical
    result=dict(scope=__doc__,complete=len(summaries)==len(cases),one_scene_one_seed=True,
        initial_models_identical=initial_models_identical,no_convergence_or_swarm_claim=True,cases=summaries)
    path=root/('ablation_summary.json' if result['complete'] else 'ablation_summary_partial.json')
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
