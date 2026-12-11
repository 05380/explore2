#!/usr/bin/env python3
"""Independently verify real measured support before entering a new safe cell."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets
from racer_rmappo.native_trajectory import VehicleLimits


def audit(run,goal_index):
    r=json.loads((run/'report.json').read_text());pc=r['task_config']['planning'];mc=r['task_config']['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    required=VehicleLimits.from_config(r['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    with np.load(run/'initial_map.npz') as d:
        before=MapSnapshot(spec,'audit',0,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
    goal=r['goals'][goal_index];target=goal['pose']['position_m'];cell=spec.index(target)
    frame=max((f for f in r['frames'] if f['stamp']['time_s']<=goal['start_time_s']+1e-8),key=lambda f:f['stamp']['time_s'])
    with np.load(run/frame['depth_evidence_path']) as d:
        after=MapSnapshot(spec,'audit',int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch'])
    initial_safe=clearance_mask(before,required,bounds,mode=pc['clearance_mode'])
    after_safe=clearance_mask(after,required,bounds,mode=pc['clearance_mode'])
    offsets=np.asarray(clearance_offsets(spec.resolution,required,pc['clearance_mode']));indices=np.asarray(cell)+offsets
    missing=indices[before.state[tuple(indices.T)]!=FREE]
    physical=[s for row in r['trace'] for s in row['substeps'] if goal['start_time_s']<=s['time_s']<=goal['end_time_s']+1e-7]
    plan=next(p for p in r['plans'] if p.get('trajectory') and p['trajectory']['trajectory_id']==goal['trajectory_id'])
    checks=dict(initial_target_uncertified=not initial_safe[cell],certified_before_planning=bool(after_safe[cell]),
        missing_support_was_nonempty=len(missing)>0,
        all_missing_support_measured=bool(np.all(after.sensor_seen[tuple(missing.T)])),
        all_missing_support_free=bool(np.all(after.state[tuple(missing.T)]==FREE)),
        route_matches_actual_map_revision=plan['route']['map_revision']==after.revision,
        trajectory_interval_certified=plan['certificate']['passed'],
        goal_physically_observed=goal['completed'] and goal['status']=='OBSERVED',
        entered_cell_during_goal=any(spec.index(s['position_m'])==cell for s in physical),
        no_teleport=not r.get('teleport_diagnostic',False),native_safety_checks_passed=r['passed'])
    if r.get('policy')=='fixed_candidate_sequence_diagnostic':
        decision=next(d for d in r['decisions'] if d['batch']['batch_id']==goal['batch_id'])
        checks['selected_exact_frozen_slot']=decision['batch']['slots'][decision['selected_index']]==goal['pose']
        checks['selected_slot_unmasked']=decision['action_mask'][decision['selected_index']]
        checks['no_action_substitution']=not decision['heuristic_fallback']
    result=dict(scope=__doc__,goal_index=goal_index,target_m=target,target_cell=cell,
        initial_missing_support_cells=len(missing),support_frame_sequence=frame['stamp']['sequence'],support_map_revision=after.revision,
        goal_start_s=goal['start_time_s'],goal_end_s=goal['end_time_s'],
        learned_selection=False,checks={k:bool(v) for k,v in checks.items()},passed=bool(all(checks.values())))
    (run/'new_cell_execution_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return 0 if result['passed'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--goal-index',type=int,default=5)
    args=p.parse_args();raise SystemExit(audit(args.run,args.goal_index))
