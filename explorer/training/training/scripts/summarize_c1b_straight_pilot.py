#!/usr/bin/env python3
"""Separate integrity from the predeclared short-corridor feasibility decision."""
import argparse, hashlib, json, math
from pathlib import Path
import yaml


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def east_progress(report, progress, completion_x):
    """Require measured motion and independently verified observation, not target x."""
    assert len(report['episodes']) == 1
    lower=report['task_config']['map']['surveyed_launch_max_m'][0]
    substeps=[s for t in report['trace'] for s in t['substeps']]
    previous=None;start=None;longest=0.;maximum=-math.inf
    for s in substeps:
        time=s['time_s'];x=s['position_m'][0]
        assert math.isfinite(time) and math.isfinite(x)
        if previous is not None:assert time>previous
        if x>lower:
            if start is None:start=time
            longest=max(longest,time-start)
        else:start=None
        maximum=max(maximum,x);previous=time
    completions=[]
    for g in progress['new_cell_goals']:
        if not g['verified_new_cell_goal_completed']:continue
        rows=[t for t in report['trace'] if t['episode_id']==g['episode_id'] and abs(t['time_s']-g['end_time_s'])<1e-6]
        assert len(rows)==1, 'exact completion telemetry required'
        if rows[0]['position_m'][0]>=completion_x:
            completions.append(dict(goal_index=g['goal_index'],actual_position_m=rows[0]['position_m'],time_s=g['end_time_s']))
    return dict(maximum_actual_x_m=maximum,longest_east_of_launch_s=longest,verified_far_observed_goals=completions)


def summarize(root):
    read=lambda p:json.loads(p.read_text())
    protocol=read(root/'protocol.json');spec=protocol['suite'];frozen=root/'frozen/training';checks={};cases={};evidence=[]
    assert spec['schema']=='c1b_straight_feasibility_pilot_v1'
    manifest=read(root/'source_manifest.json')
    checks['frozen_source_manifest']=sha(root/'source_manifest.json')==protocol['source_manifest_sha256'] and all(sha(frozen/p)==h for p,h in manifest.items())
    checks['frozen_suite']=sha(root/'suite.yaml')==protocol['suite_sha256'] and yaml.safe_load((root/'suite.yaml').read_text())==spec
    checks['checkpoint_unchanged']=all(sha(root/c['file'])==c['sha256']==sha(Path(c['source'])) for c in protocol['checkpoints'].values())
    checks['parent_verification_preserved']=sha(Path(protocol['parent'])/'verification.json')==protocol['parent_verification_sha256']
    status=read(root/'driver_status.json')
    checks['three_runs_and_audits_exited_zero']=status['status']=='complete' and status['completed_cases']==3 and len(status['stages'])==6 and all(s['exit_code']==0 for s in status['stages'])
    observations=[];frames=0;reports={}
    for item in protocol['planned']:
        name=item['name'];directory=root/name;r=read(directory/'report.json');gate=read(directory/'evaluation_gate.json');depth=read(directory/'depth_evidence_audit.json');progress=read(directory/'curriculum_progress_audit.json');s=gate['summary'];reports[name]=r
        checks[name+':native_and_full_audit']=r['passed'] and all(r['checks'].values()) and gate['passed'] and all(gate['checks'].values()) and progress['passed']
        checks[name+':report_hash']=sha(directory/'report.json')==gate['report_sha256']
        checks[name+':runtime_exact']=all(sha(frozen/p)==h for p,h in r['source_sha256'].items())
        checks[name+':task_exact']=r['task_config']==yaml.safe_load((frozen/'configs'/item['config']).read_text())
        checks[name+':only_geometry_and_evaluation_labels_change']=all(r['task_config'][k]==v for k,v in protocol['base_task'].items() if k not in ('scene_override','comparison','diagnostic_scope'))
        checks[name+':full_budget']=s['eval_steps']==spec['steps']==96 and math.isclose(sum(t['elapsed_s'] for t in r['transitions']),96.,abs_tol=1e-4)
        count=len(list((directory/'depth_frames').glob('*.npz')));frames+=count
        checks[name+':depth_complete']=depth['passed'] and depth['frames']==count==481
        checks[name+':no_updates']=not r.get('training_updates') and r['checks']['no_parameter_changes']
        if item['checkpoint'] is not None:checks[name+':checkpoint_exact']=r['comparison_checkpoint']['sha256']==protocol['checkpoints'][item['checkpoint']]['sha256']
        measured=east_progress(r,progress,spec['gate']['minimum_observed_completion_x_m']);g=spec['gate']
        criteria=dict(new_information=s['new_sensor_voxels']>=g['minimum_new_voxels'],new_safe_cells=s['first_certified_connected_cells']>=g['minimum_new_safe_cells'],
            reached_new_cells=s['distinct_new_cells_with_completed_observation']>=g['minimum_new_cells_observed'],
            sustained_east_motion=measured['longest_east_of_launch_s']>=g['minimum_east_of_launch_s'],
            completed_far_observation=len(measured['verified_far_observed_goals'])>=g['minimum_far_observed_goals'],
            outer_gap=s['run_minimum_outer_gap_m']>=g['minimum_outer_gap_m'],planner_failures=s['planner_failures']<=g['maximum_planner_failures'],
            safety_overrides=s['safety_overrides']<=g['maximum_safety_overrides'],terminations=s['terminated']<=g['maximum_terminations'])
        valid_east=sum(any(p is not None and d['action_mask'][i] and p['position_m'][0]>r['task_config']['map']['surveyed_launch_max_m'][0] for i,p in enumerate(d['batch']['slots'])) for d in r['decisions'])
        cases[item['variant']]=dict(passed=all(criteria.values()),checks=criteria,summary=s,**measured,
            decisions_with_valid_east_outside_pose=valid_east,
            frames_without_valid_depth=sum(f['fusion']['valid_rays']==0 for f in r['frames']),
            last_24_steps_new_voxels=sum(t['new_sensor_voxels'] for t in r['transitions'][-24:]))
        observations.append(gate['initial_observation_sha256'])
        evidence.extend([directory/'report.json',directory/'evaluation_gate.json',directory/'depth_evidence_audit.json',directory/'curriculum_progress_audit.json'])
    checks['same_initial_policy_input']=len(set(observations))==1
    checks['same_physics']=len({json.dumps(r['config'],sort_keys=True) for r in reports.values()})==1
    checks['same_runtime_across_selectors']=len({json.dumps({p:h for p,h in r['source_sha256'].items() if p.endswith('.py')},sort_keys=True) for r in reports.values()})==1
    checks['all_depth_frames']=frames==1443
    checks['no_training']=protocol['training_steps']==0
    if 'reference_reports_sha256' in spec:checks['previous_failure_preserved']=all(sha(Path(p))==h for p,h in spec['reference_reports_sha256'].items())
    passing=[name for name,c in cases.items() if c['passed']]
    evidence.extend([root/'protocol.json',root/'suite.yaml',root/'source_manifest.json',root/'driver_status.json'])
    result=dict(passed=all(checks.values()),checks=checks,failures=[k for k,v in checks.items() if not v],cases=cases,passing_selectors=passing,
        feasibility_gate_passed=all(checks.values()) and bool(passing),depth_frames=frames,training_steps=0,
        evidence=[dict(path=str(p),sha256=sha(p)) for p in evidence],
        scope='Single-scene geometry transfer pilot. Integrity, feasibility and learning are distinct. Not a C1 mastery, reward-change or swarm result.')
    (root/'pilot_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(root=str(root),passed=result['passed'],checks=len(checks),feasible=result['feasibility_gate_passed'],passing=passing,
        cases={n:dict(new_voxels=c['summary']['new_sensor_voxels'],opened=c['summary']['first_certified_connected_cells'],reached_observed=c['summary']['distinct_new_cells_with_completed_observation'],max_x=c['maximum_actual_x_m'],outside_s=c['longest_east_of_launch_s'],valid_east_choices=c['decisions_with_valid_east_outside_pose'],failed=[k for k,v in c['checks'].items() if not v]) for n,c in cases.items()}),indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',type=Path,nargs='+');args=p.parse_args()
    results=[summarize(root.resolve()) for root in args.roots]
    raise SystemExit(0 if all(r['passed'] for r in results) else 2)
