#!/usr/bin/env python3
"""Summarize one C0 pilot without confusing yaw observation with exploration."""
import argparse,hashlib,json,math
from pathlib import Path


def summarize(root):
    training=json.loads((root/'pilot_train/summary.json').read_text())
    audit=json.loads((root/'pilot_train/parallel_audit.json').read_text())
    gates={name:json.loads((root/name/'evaluation_gate.json').read_text()) for name in ('rule','initial','final')}
    reports={name:json.loads((root/name/'report.json').read_text()) for name in gates}
    checks=dict(rule_feasible=json.loads((root/'rule_gate.json').read_text())['passed'],
        fresh_training=training['initial_train_steps']==0 and training.get('weights_initialization') is None and training.get('resume') is None,
        complete_pilot=training['passed'] and training['completed_steps']==512,
        full_training_audit=audit['passed'] and audit['sensor_audits_included'],
        no_training_teacher='rule_guidance' not in training['settings'],
        all_evaluations_audited=all(g['passed'] for g in gates.values()),
        same_initial_observation=len({g['initial_observation_sha256'] for g in gates.values()})==1,
        same_tasks=all(r['task_config']==reports['rule']['task_config'] for r in reports.values()),
        same_sensors_physics=all(r['config']==reports['rule']['config'] and r['vehicle']==reports['rule']['vehicle'] for r in reports.values()))
    cases={}
    for name,g in gates.items():
        s=g['summary'];cases[name]={k:s[k] for k in ['new_sensor_voxels','return_sum','completed_goals','distinct_observed_headings','first_certified_connected_cells','max_excursion_m','run_minimum_outer_gap_m','safety_overrides','terminated']}
        cases[name]['wait_decisions']=sum(t['requested']=='WAIT' for t in reports[name]['transitions'])
    initial,final=cases['initial'],cases['final']
    native=json.loads((root/'pilot_train/worker_0/report.json').read_text())
    episodes=native['episodes']
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,
        training_episodes=len(episodes),training_completed_goals=sum(e['completed_goals'] for e in episodes),
        training_episodes_with_positive_information=sum(e['new_sensor_voxels']>0 for e in episodes),
        one_case_changes=dict(new_sensor_voxels=final['new_sensor_voxels']-initial['new_sensor_voxels'],return_sum=final['return_sum']-initial['return_sum'],
            distinct_observed_headings=final['distinct_observed_headings']-initial['distinct_observed_headings']),
        one_case_improved=final['new_sensor_voxels']>initial['new_sensor_voxels'] and final['return_sum']>initial['return_sum'],
        scope='512 PPO steps, one training seed, one room, eight headings at fixed position. Tests active observation only.',
        translation_learned=False,outward_exploration_proven=False,region_completion_proven=False,generalization_proven=False,swarm_proven=False)
    (root/'course_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def summarize_pair(root, kind):
    """Keep the exploratory v1 shift and post-fix v2 comparison separate."""
    base=root/'direct_anchor_recheck' if kind=='direct-anchor' else root
    names=('initial','final') if kind=='direct-anchor' else ('initial_shift','final_shift')
    reports={k:json.loads((base/n/'report.json').read_text()) for k,n in zip(('initial','final'),names)}
    gates={k:json.loads((base/n/'evaluation_gate.json').read_text()) for k,n in zip(('initial','final'),names)}
    initial,final=reports['initial'],reports['final']
    expected='stationary_scan_v2' if kind=='direct-anchor' else 'stationary_scan_v1'
    checks={
        'full_audits':all(g['passed'] for g in gates.values()),
        'audited_reports_unchanged':all(hashlib.sha256((base/n/'report.json').read_bytes()).hexdigest()==gates[k]['report_sha256'] for k,n in zip(('initial','final'),names)),
        'same_initial_observation':gates['initial']['initial_observation_sha256']==gates['final']['initial_observation_sha256'],
        'same_task':initial['task_config']==final['task_config'],
        'same_sensor_physics_vehicle':initial['config']==final['config'] and initial['vehicle']==final['vehicle'],
        'same_evaluation_sources':initial['source_sha256']==final['source_sha256'],
        'same_existing_checkpoints':all(gates[k]['summary']['checkpoint_parameter_sha256']==json.loads((root/k/'evaluation_gate.json').read_text())['summary']['checkpoint_parameter_sha256'] for k in gates),
        'complete_32_second_budget':all(g['summary']['eval_steps']==32 and abs(sum(t['elapsed_s'] for t in r['transitions'])-32)<1e-4 for r,g in zip(reports.values(),gates.values())),
        'expected_candidate_version':all(r['task_config']['mission']['active_observation']['selection']==expected for r in reports.values()),
    }
    diagnostics={}
    if kind=='direct-anchor':
        goal_plans=[p for r in reports.values() for p in r['plans'] if p['kind']=='GOAL']
        checks['certified_direct_routes']=bool(goal_plans) and all(len(p['route']['points'])==2 and p['certificate']['passed'] and abs(p['route']['length_m']-math.dist(*p['route']['points']))<1e-9 for p in goal_plans)
        diagnostics['max_position_control_distance_from_anchor_m']=max(math.dist(c,p['route']['points'][-1]) for p in goal_plans for c in p['trajectory']['position_controls'])
        diagnostics['max_actual_excursion_m']=max(g['summary']['max_excursion_m'] for g in gates.values())
    keys=('new_sensor_voxels','return_sum','completed_goals','distinct_observed_headings','first_certified_connected_cells','max_excursion_m','run_minimum_outer_gap_m','planner_failures','safety_overrides','terminated','wait_decisions')
    cases={k:{field:g['summary'][field] for field in keys} for k,g in gates.items()}
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,diagnostics=diagnostics,
        candidate_version=expected,retrained_for_this_pair=False,
        scope='One matched 32-second pair of initial and +512 PPO weights; '+('post-fix direct anchor execution.' if kind=='direct-anchor' else 'exploratory heldout start, selected after training; v1 voxel-center detour remains.'),
        one_case_improved=cases['final']['new_sensor_voxels']>cases['initial']['new_sensor_voxels'] and cases['final']['return_sum']>cases['initial']['return_sum'],
        translation_learned=False,outward_exploration_proven=False,region_completion_proven=False,generalization_proven=False,swarm_proven=False)
    target=base/'comparison.json' if kind=='direct-anchor' else root/'heldout_comparison.json'
    target.write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--pair',choices=['direct-anchor','heldout']);a=p.parse_args();r=summarize_pair(a.root,a.pair) if a.pair else summarize(a.root)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
