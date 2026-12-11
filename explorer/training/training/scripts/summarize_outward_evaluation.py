#!/usr/bin/env python3
"""Read-only eastward progress summary from audited native evaluations.

No new success gate. Distinguishes real outward movement, opening a route,
selecting an available outward candidate, and measured observation progress.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np


def summarize(directory):
    paths={key:directory/name for key,name in [('report','report.json'),('gate','evaluation_gate.json'),('progress','curriculum_progress_audit.json')]}
    sources={key:path.read_bytes() for key,path in paths.items()}
    report,gate,progress=(json.loads(sources[k]) for k in ('report','gate','progress'))
    if not gate['passed'] or not progress['passed']:raise ValueError('completed independent integrity audits required')
    if hashlib.sha256(sources['report']).hexdigest()!=gate['report_sha256']:raise ValueError('report changed after audit')
    episodes=[e for e in report['episodes'] if e['phase']=='eval']
    if len(episodes)!=1:raise ValueError('one fixed-policy evaluation episode required')
    ep=episodes[0];rows=[r for r in report['trace'] if r['episode_id']==ep['episode_id']]
    substeps=[s for row in rows for s in row['substeps']]
    boundary=report['task_config']['map']['surveyed_launch_max_m'][0]
    far=report['task_config'].get('outward_evaluation',{}).get('far_view_min_x_m',boundary+.5)
    start=None;longest=0.
    for s in substeps:
        if s['position_m'][0]>boundary:
            if start is None:start=s['time_s']
            longest=max(longest,s['time_s']-start)
        else:start=None
    actual_by_time={round(r['time_s'],6):r for r in rows}
    verified_far=[]
    for goal in progress['new_cell_goals']:
        if not goal['verified_new_cell_goal_completed']:continue
        actual=actual_by_time[round(goal['end_time_s'],6)]['position_m']
        if actual[0]>=far:verified_far.append(dict(goal_index=goal['goal_index'],target_cell=goal['target_cell'],actual_position_m=actual,time_s=goal['end_time_s']))
    transitions=report['transitions'];potential=sum(t['reward_components'].get('task_potential',0.) for t in transitions)
    observations=report['comparison_records']
    available=[r for r in observations if r['diagnostic']['valid_outside_launch_count']>0]
    selected=0
    decisions={d['batch']['batch_id']:d for d in report['decisions']}
    for t in transitions:
        if t['requested']!='POSE':continue
        decision=decisions[t['batch_id']];pose=decision['batch']['slots'][decision['selected_index']]
        if pose['position_m'][0]>boundary:selected+=1
    task=report['task_config'];shape=tuple(task['map']['shape']);grid_shape=tuple(task['region_tasks']['grid_shape'])
    assignments=[x['assignment'] for x in report['assignments'] if x['assignment']['episode_id']==ep['episode_id']]
    blocks=np.indices(shape).reshape(3,-1).T//(np.array(shape)//grid_shape)
    ids=np.ravel_multi_index(blocks.T,grid_shape).reshape(shape)
    mask=np.isin(ids,assignments[-1]['task_ids'])
    frame=next(f for f in reversed(report['frames']) if f['stamp']['episode_id']==ep['episode_id'])
    depth_path=directory/frame['depth_evidence_path']
    with np.load(depth_path) as data:
        task_unknown=int(np.count_nonzero(mask & (data['state_after']==-1)))
        task_measured=int(np.count_nonzero(mask & data['sensor_seen_after']))
    return dict(directory=str(directory.resolve()),
        assigned_task_voxels=int(mask.sum()),assigned_unknown_voxels=task_unknown,assigned_sensor_seen_voxels=task_measured,
        final_depth_evidence_sha256=hashlib.sha256(depth_path.read_bytes()).hexdigest(),
        assigned_unknown_metric_is_not_completion=True,source_sha256={k:hashlib.sha256(v).hexdigest() for k,v in sources.items()},
        integrity_passed=True,protocol_outward_gate=gate['outward_gate_passed'],
        east_boundary_x_m=boundary,far_observation_x_m=far,maximum_actual_x_m=max(s['position_m'][0] for s in substeps),
        longest_continuous_east_outside_s=longest,verified_far_observation_events=verified_far,
        distinct_verified_far_observed_cells=len({tuple(g['target_cell']) for g in verified_far}),
        opportunities_with_any_valid_outside_launch_candidate=len(available),selected_east_pose_actions=selected,
        opportunities_with_positive_task_progress=sum(r['diagnostic']['valid_task_progress_count']>0 for r in observations),
        last_120_steps_new_voxels=sum(t['new_sensor_voxels'] for t in transitions[-120:]),
        last_120_steps_assigned_new_voxels=sum(t['assigned_new_sensor_voxels'] for t in transitions[-120:]),
        measured_new_voxels=sum(t['new_sensor_voxels'] for t in transitions),
        first_safe_connected_cells=progress['episodes'][0]['first_certified_connected_cells'],
        task_potential_return=potential,unshaped_return=sum(t['reward'] for t in transitions)-potential,
        minimum_actual_outer_gap_m=report['metrics']['min_actual_surface_gap_lower_bound_m'],
        scope='Actual east movement and audited new-cell observations; no full-region/swarm completion claim. Outside-candidate count covers all launch-box faces.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=dict(evaluations=[summarize(d) for d in a.directories],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('source_sha256','verified_far_observation_events')} for r in result['evaluations']],indent=2))
