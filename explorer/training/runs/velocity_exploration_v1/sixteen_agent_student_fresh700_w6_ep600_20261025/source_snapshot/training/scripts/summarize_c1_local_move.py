#!/usr/bin/env python3
"""Summarize the fixed C1a pilot; integrity is distinct from learning success."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(root):
    read=lambda p:json.loads(p.read_text())
    train=read(root/'pilot_train/summary.json')
    audit=read(root/'pilot_train/parallel_audit.json')
    names=('rule','fresh_greedy','before_greedy','after_greedy','before_sampled','after_sampled','before_shift','after_shift')
    gates={n:read(root/n/'evaluation_gate.json') for n in names}
    reports={n:read(root/n/'report.json') for n in names}
    checks=dict(rule_bridge_feasible=read(root/'rule_gate.json')['passed'],
        full_training_audit=audit['passed'] and audit['sensor_audits_included'] and not audit['partial'],
        full_pilot=train['passed'] and train['completed_steps']==768 and train['collection']['workers']==2,
        no_training_teacher='rule_guidance' not in train['settings'],
        initial_evaluations_use_imported_weights=all(gates[n]['summary']['checkpoint_parameter_sha256']==train['initial_model_sha256'] for n in ('before_greedy','before_sampled','before_shift')),
        all_evaluations_audited=all(g['passed'] for g in gates.values()),
        report_hashes_unchanged=all(hashlib.sha256((root/n/'report.json').read_bytes()).hexdigest()==gates[n]['report_sha256'] for n in names))
    comparisons={}
    for mode in ('greedy','sampled','shift'):
        a,b='before_'+mode,'after_'+mode
        checks[mode+':same_task']=reports[a]['task_config']==reports[b]['task_config']
        checks[mode+':same_sensor_physics_vehicle']=reports[a]['config']==reports[b]['config'] and reports[a]['vehicle']==reports[b]['vehicle']
        checks[mode+':same_initial_observation']=gates[a]['initial_observation_sha256']==gates[b]['initial_observation_sha256']
        checks[mode+':same_runtime_sources']=reports[a]['source_sha256']==reports[b]['source_sha256']
        checks[mode+':full_96s']=all(gates[n]['summary']['eval_steps']==96 and abs(sum(t['elapsed_s'] for t in reports[n]['transitions'])-96)<1e-4 for n in (a,b))
        comparisons[mode]={k:gates[b]['summary'][k]-gates[a]['summary'][k] for k in ('new_sensor_voxels','return_sum','first_certified_connected_cells','distinct_new_cells_with_completed_observation','completed_goals')}
    checks['fresh_baseline_same_initial_observation']=gates['fresh_greedy']['initial_observation_sha256']==gates['before_greedy']['initial_observation_sha256']
    checks['final_evaluations_same_model']=len({gates[n]['summary']['checkpoint_parameter_sha256'] for n in names if n.startswith('after_')})==1
    keys=('new_sensor_voxels','return_sum','completed_goals','first_certified_connected_cells','distinct_new_cells_with_completed_observation','max_excursion_m','longest_outside_launch_s','run_minimum_outer_gap_m','planner_failures','safety_overrides','terminated')
    cases={}
    for n in names:
        g,r=gates[n],reports[n];s=g['summary'];cases[n]={k:s[k] for k in keys}
        cases[n]['wait_decisions']=sum(t['requested']=='WAIT' for t in r['transitions'])
        cases[n]['no_valid_depth_goals']=sum(g['status']=='NO_VALID_DEPTH' for g in r['goals'])
    workers=[read(root/'pilot_train'/f'worker_{i}'/'report.json') for i in range(2)]
    episodes=[e for worker in workers for e in worker['episodes']]
    progress=[read(root/'pilot_train'/f'worker_{i}'/'curriculum_progress_audit.json') for i in range(2)]
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,changes_from_imported_c0_weights=comparisons,
        training=dict(steps=train['completed_steps'],updates=len(train['updates']),episodes=len(episodes),
            episodes_with_information=sum(e['new_sensor_voxels']>0 for e in episodes),
            episodes_with_new_connected_cells=sum(e['first_certified_connected_cells']>0 for p in progress for e in p['episodes']),
            episodes_with_verified_new_cell_observation=sum(e['unique_new_cells_at_completed_goals']>0 for p in progress for e in p['episodes']),
            completed_goals=sum(e['completed_goals'] for e in episodes)),
        scope='One 768-step two-world C1a pilot initialized from C0 weights. One nominal layout and one predeclared shifted start; categorical mode uses one action seed.',
        curriculum_mastered=False,region_completion_proven=False,swarm_proven=False,
        note='passed refers to matched evidence integrity, not monotonic improvement, convergence, or promotion to a harder stage.')
    (root/'course_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    result=summarize(args.root);print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 2)
