#!/usr/bin/env python3
"""Summarize completed native checkpoint evaluations without a convergence claim."""
import argparse
from collections import Counter
import hashlib,json,math
from pathlib import Path


def summarize(root):
    driver=json.loads((root/'driver_status.json').read_text())
    audit=json.loads((root/'progress_train/parallel_audit.json').read_text())
    curves=json.loads((root/'evaluation_curves.json').read_text())
    training=json.loads((root/'progress_train/summary.json').read_text())
    training_reward=training['task_config'].get('exploration_reward')
    if not training_reward or training_reward['version']!='measured_progress_v1':
        raise ValueError('expected measured-progress training reward for explicit rescoring')
    checks=dict(protocol_complete=driver.get('protocol_complete') is True,training_audit=audit['passed'],six_cases=len(curves)==6)
    rows=[];initials={};conditions={}
    for name,gate in sorted(curves.items()):
        directory=root/'evaluations'/name
        report=json.loads((directory/'report.json').read_text())
        progress=json.loads((directory/'curriculum_progress_audit.json').read_text())
        reward_audit=json.loads((directory/'measured_reward_audit.json').read_text())
        step=int(report['comparison_checkpoint']['train_steps']);layout=name.rsplit('_',1)[-1]
        checks[name+':integrity']=bool(gate['passed'] and report['passed'] and progress['passed'] and gate['summary']['loaded_eval_actions_exact'])
        checks[name+':independent_reward_audit']=reward_audit['passed']
        checks[name+':full_budget']=len(report['transitions'])==96 and all(t['phase']=='eval' for t in report['transitions'])
        initial=report['comparison_summary']['initial_observation_sha256']
        if layout in initials:checks[name+':same_initial_observation']=initials[layout]==initial
        initials[layout]=initial
        condition={k:report[k] for k in ('config','task_config','vehicle')}
        if layout in conditions:checks[name+':same_conditions']=conditions[layout]==condition
        conditions[layout]=condition
        transitions=report['transitions'];terms=Counter()
        for t in transitions:terms.update(t['reward_components'])
        total=sum(t['reward'] for t in transitions)
        checks[name+':reward_sum']=math.isclose(sum(terms.values()),total,abs_tol=1e-7)
        summary=gate['summary'];late=transitions[-32:]
        # Derived score only: keep all original rewards and reports unchanged.
        rescored_parts=Counter(terms)
        rescored_parts['target_switch']=-training_reward['voluntary_abandon_cost']*sum(t['switched'] for t in transitions)
        wait_count=sum(g['status']=='WAIT' for g in report['goals'])
        rescored_parts['voluntary_wait_abandonment']=-training_reward['voluntary_abandon_cost']*wait_count
        rescored_parts['connected_progress']=training_reward['connected_weight_per_m3']*sum(t['first_certified_cells_this_step'] for t in transitions)*report['task_config']['map']['resolution']**3
        checks[name+':independent_connected_total']=sum(ep['new_connected_cells'] for ep in reward_audit['episodes'])==sum(t['first_certified_cells_this_step'] for t in transitions)
        checks[name+':independent_wait_total']=sum(ep['voluntary_wait_abandonments'] for ep in reward_audit['episodes'])==wait_count
        distinct=sum(g.get('first_completed_visit_to_this_new_cell',False) for g in progress['new_cell_goals'])
        signatures=[(*[round(x,4) for x in g['pose']['position_m']],round(math.atan2(math.sin(g['pose']['yaw_rad']),math.cos(g['pose']['yaw_rad'])),4)) for g in report['goals']]
        rows.append(dict(case=name,checkpoint_steps=step,layout=layout,
            new_connected_cells=summary['first_certified_connected_cells'],strict_new_cell_goal_completions=summary['new_certified_target_goals_completed_in_cell'],distinct_new_cells_completed=distinct,
            new_sensor_voxels=summary['new_sensor_voxels'],assigned_new_sensor_voxels=summary['assigned_new_sensor_voxels'],return_sum=total,reward_terms=dict(terms),evaluation_reward_version=reward_audit['version'],
            derived_return_under_training_reward=sum(rescored_parts.values()),derived_reward_terms=dict(rescored_parts),
            completed_goals=summary['completed_goals'],path_length_m=summary['path_length_m'],max_excursion_m=summary['max_excursion_m'],
            outside_seconds=summary['longest_outside_launch_s'],outside_candidate_decisions=report['comparison_summary']['outside_candidate_decisions'],
            pose_choices=len(signatures),unique_selected_poses=len(set(signatures)),repeated_pose_choices=len(signatures)-len(set(signatures)),
            last_32_decisions=dict(new_sensor_voxels=sum(t['new_sensor_voxels'] for t in late),new_connected_cells=sum(t['first_certified_cells_this_step'] for t in late),no_new_information_steps=sum(t['new_sensor_voxels']==0 for t in late)),
            minimum_hull_gap_m=summary['run_minimum_outer_gap_m'],max_acceleration_mps2=report['metrics']['max_actual_acceleration_mps2']))
    result=dict(passed=all(checks.values()),checks=checks,rows=rows,
        training_reward_config=training_reward,
        evaluation_reward_matches_training=all(r['evaluation_reward_version']==training_reward['version'] for r in rows),
        score_note='Original returns retain the evaluation reward; training-objective returns are explicitly derived offline from independently audited maps/events, not new rollouts.',
        scope='Three room-trained checkpoints, one seed, one 96-second rollout per layout. Integrity is not learning improvement; no statistical convergence claim.',
        source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'driver_status.json',root/'evaluation_curves.json',root/'progress_train/parallel_audit.json']},
        sustained_exploration_demonstrated=False,swarm_validated=False)
    (root/'checkpoint_evaluation_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError({k:v for k,v in checks.items() if not v})
    return result


def plot(root, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for layout,color in [('room','#126e82'),('heldout','#b56238')]:
        rows=sorted((r for r in result['rows'] if r['layout']==layout),key=lambda r:r['checkpoint_steps'])
        steps=[r['checkpoint_steps'] for r in rows]
        for ax,metric,label in zip(axes,['new_connected_cells','distinct_new_cells_completed','derived_return_under_training_reward'],['New connected safe cells','Distinct new cells reached and observed','Derived training-objective return']):
            ax.plot(steps,[r[metric] for r in rows],marker='o',color=color,label=layout)
            ax.set(xlabel='Cumulative training steps',ylabel=label,xticks=steps)
            ax.grid(alpha=.2)
    axes[0].set_ylim(bottom=0);axes[1].set_ylim(bottom=0);axes[0].legend()
    fig.suptitle('Native PPO evaluations: fixed 96 s | one seed and one rollout per layout')
    path=root/'checkpoint_evaluation_curves.png';fig.savefig(path,dpi=170);plt.close(fig)
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('--plot',action='store_true');args=parser.parse_args()
    result=summarize(args.root)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','source_sha256')},indent=2))
    if args.plot:print(plot(args.root,result))
