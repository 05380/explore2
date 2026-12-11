#!/usr/bin/env python3
"""Independently audit new whole-voxel routing cells on a recorded observed map.

All occupied/unknown voxel boxes and the map exterior participate in the direct
AABB oracle. New endpoint splines are separately certified; this is offline
replay on a final snapshot, not reconstruction of a historical online decision.
"""
import argparse,json,sys,math
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE
from racer_rmappo.exploration_planning import clearance_mask,_reachable,astar
from racer_rmappo.native_trajectory import VehicleLimits,plan_bspline


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();r=json.loads(args.report.read_text());d=np.load(args.report.parent/'final_map.npz')
    spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
    snap=MapSnapshot(spec,'whole_voxel_replay',1,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
    limits=VehicleLimits.from_config(r['vehicle']);pc=r['task_config']['planning'];clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    start=r['trace'][-1]['position_m'];yaw=r['trace'][-1]['yaw_rad'];origin=r['frames'][0]['position_m']
    cube=clearance_mask(snap,clearance,bounds)
    euclidean=clearance_mask(snap,clearance,bounds,mode='whole_voxel_euclidean')
    old,_=_reachable(snap,cube,start);new,_=_reachable(snap,euclidean,start)
    # Independent all-pairs voxel-box oracle (no stencil lookup).
    blocked=np.argwhere(snap.state!=FREE)
    blo=np.asarray(spec.origin)+blocked*spec.resolution;bhi=blo+spec.resolution
    lower=math.inf
    for cell in np.argwhere(euclidean):
        lo=np.asarray(spec.origin)+cell*spec.resolution;hi=lo+spec.resolution
        distance=min(np.min(lo-spec.origin),np.min(spec.upper-hi),
            np.linalg.norm(np.maximum(np.maximum(blo-hi,lo-bhi),0),axis=1).min(initial=np.inf))
        assert distance>=clearance-1e-10,(cell,distance,clearance)
        lower=min(lower,float(distance))
    assert np.all(~cube|euclidean)
    trajectories=[]
    for cell in sorted(new.keys()-old.keys()):
        target=spec.center(cell)
        route=astar(snap,start,target,clearance,bounds,safe=euclidean)
        assert route.status=='OK'
        trajectory,certificate=plan_bspline(snap,route,limits,start_yaw=yaw,goal_yaw=yaw,
            start_time=0.,velocity=r['trace'][-1]['linear_velocity_mps'],tracking_margin=pc['tracking_margin_m'],
            acceleration_fraction=pc['reference_acceleration_fraction'])
        trajectories.append(dict(cell=cell,target_m=target.tolist(),route_length_m=route.length_m,
            certificate=certificate,trajectory_duration_s=trajectory.duration if trajectory else None))
    def stats(graph):
        return dict(reachable_cells=len(graph),outside_prior=sum(not snap.trusted_launch[c] for c in graph),
            max_cell_center_excursion_m=max((math.dist(spec.center(c),origin) for c in graph),default=0.))
    output=dict(schema='whole_voxel_offline_route_audit',source_report=str(args.report),
        final_snapshot_replay=True,historical_decision_reconstructed=False,required_clearance_m=clearance,
        exact_all_box_oracle_passed=True,whole_voxel_clearance_lower_bound_m=lower,
        cube=stats(old),euclidean=stats(new),new_endpoint_count=len(trajectories),
        certified_splines=sum(t['certificate']['passed'] for t in trajectories),
        rejected_reasons=dict(Counter(t['certificate']['reason'] for t in trajectories if not t['certificate']['passed'])),
        new_endpoint_trials=trajectories)
    path=args.report.parent/'whole_voxel_route_audit.json';path.write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='new_endpoint_trials'},indent=2))


if __name__=='__main__':main()
