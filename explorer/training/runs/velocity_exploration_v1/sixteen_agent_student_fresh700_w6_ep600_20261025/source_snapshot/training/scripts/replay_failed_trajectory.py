#!/usr/bin/env python3
"""Replay a rejected route on the SAVED FINAL map; not the historical map.

The original per-decision voxel volume was not saved. This diagnostic reports
that distinction and never treats a successful replay as native flight evidence.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import Route
from racer_rmappo.native_trajectory import VehicleLimits,BSplineTrajectory,plan_bspline


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    parser.add_argument('--output',type=Path,help='Separate output; original evidence is never overwritten by default')
    args=parser.parse_args();r=json.loads(args.report.read_text());limits=VehicleLimits.from_config(r['vehicle'])
    lo=np.array(r['task_config']['map']['surveyed_launch_min_m']);hi=np.array(r['task_config']['map']['surveyed_launch_max_m'])
    failed=next(p for p in r['plans'] if p['certificate']['reason']=='TIME_SCALING_FAILED'
        and np.any((np.array(p['route']['points'][-1])<lo)|(np.array(p['route']['points'][-1])>hi)))
    decision=next(d for d in r['decisions'] if any(p and p['candidate_id']==failed['candidate_id'] for p in d['batch']['slots'])
        and d['batch']['map_revision']==failed['route']['map_revision'])
    pose=next(p for p in decision['batch']['slots'] if p and p['candidate_id']==failed['candidate_id'])
    state=min(r['trace'],key=lambda row:abs(row['time_s']-decision['time_s']))
    assert abs(state['time_s']-decision['time_s'])<1e-5
    assert np.allclose(state['position_m'],failed['route']['points'][0],atol=1e-5)
    d=np.load(args.report.parent/'final_map.npz')
    spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
    snap=MapSnapshot(spec,r['frames'][0]['stamp']['episode_id'],r['frames'][-1]['fusion']['revision'],r['frames'][-1]['stamp']['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
    route=Route('OK',snap.revision,tuple(tuple(p) for p in failed['route']['points']),failed['route']['length_m'],failed['route']['expanded'])
    derivative_trace=[];original=BSplineTrajectory.derivative_bounds
    def record_bounds(trajectory):
        bounds=original(trajectory)
        derivative_trace.append(dict(duration_s=trajectory.duration,bounds=bounds,
            control_extent_m=np.ptp(trajectory.positions,axis=0).tolist()))
        return bounds
    BSplineTrajectory.derivative_bounds=record_bounds
    try:
        trajectory,certificate=plan_bspline(snap,route,limits,start_yaw=state['yaw_rad'],goal_yaw=pose['yaw_rad'],
            start_time=decision['time_s'],velocity=state['linear_velocity_mps'],
            tracking_margin=r['task_config']['planning']['tracking_margin_m'],
            acceleration_fraction=r['task_config']['planning']['reference_acceleration_fraction'])
    finally:
        BSplineTrajectory.derivative_bounds=original
    result=dict(scope='Offline old route + saved FINAL map, not exact historical map replay or native flight',
        original_map_revision=failed['route']['map_revision'],replay_map_revision=snap.revision,
        candidate=pose,original_certificate=failed['certificate'],
        replay_certificate=certificate,derivative_trace=derivative_trace,
        input_velocity_mps=state['linear_velocity_mps'],route=failed['route'])
    path=args.output or args.report.parent/'retiming_replay_current.json';path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
