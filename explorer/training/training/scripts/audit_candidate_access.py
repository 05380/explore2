#!/usr/bin/env python3
"""Replay decision-time observed maps; check fixed diagnostic poses in actor slots.

This is an offline action-availability audit, not a policy or training dataset.
Only frames already captured at goal start enter candidate generation. The
requested diagnostic pose is used solely for measuring the generated batch.
"""
from pathlib import Path
from dataclasses import asdict
import argparse, hashlib, json, math, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import generate_candidates,clearance_mask,astar
from racer_rmappo.active_observation import augment_clearance_views
from racer_rmappo.native_trajectory import VehicleLimits


def audit(run, max_views=None, max_positions=None, selection=None):
    report=json.loads((run/'report.json').read_text())
    task=report['task_config'];pc=task['planning'];mc=task['map'];config=report['config']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    clearance=VehicleLimits.from_config(report['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    bounds=(config['scene']['flight_bounds_min_m'],config['scene']['flight_bounds_max_m'])
    cfg=task['mission'].get('active_observation',{})
    max_views=cfg.get('max_views',16) if max_views is None else max_views
    max_positions=cfg.get('max_positions',12) if max_positions is None else max_positions
    selection=cfg.get('selection','weighted_coverage_v1') if selection is None else selection
    rows=[]
    for i,goal in enumerate(report['goals']):
        if goal['pose']['source']!='active_sweep':continue
        time=goal['start_time_s']
        frame=max((f for f in report['frames'] if f['stamp']['time_s']<=time+1e-8),key=lambda f:f['stamp']['time_s'])
        with np.load(run/frame['depth_evidence_path']) as data:
            snapshot=MapSnapshot(spec,frame['stamp']['episode_id'],int(data['map_revision_after']),float(data['time_s']),data['state_after'],data['sensor_seen_after'],data['trusted_launch'])
        start=goal['initial_position_m']
        safe=clearance_mask(snapshot,clearance,bounds,mode=pc['clearance_mode'])
        batch=generate_candidates(snapshot,start,slots=pc['slots'],clearance_m=clearance,bounds=bounds,
            local_route_m=pc['local_route_m'],standoff_m=pc['frontier_standoff_m'],camera=config['camera'],clearance_mode=pc['clearance_mode'])
        batch,features,details=augment_clearance_views(snapshot,batch,start,config['camera'],safe,clearance,[],time,
            cooldown_s=0.,max_views=max_views,max_positions=max_positions,local_route_m=pc['local_route_m'],bounds=bounds,
            subvoxel_offset_fraction=cfg.get('subvoxel_offset_fraction',.48),clearance_mode=pc['clearance_mode'],selection=selection)
        requested=goal['pose']; comparisons=[]
        for index,pose in enumerate(batch.slots):
            if pose is None:continue
            distance=math.dist(requested['position_m'],pose.position_m)
            yaw=abs(math.atan2(math.sin(requested['yaw_rad']-pose.yaw_rad),math.cos(requested['yaw_rad']-pose.yaw_rad)))
            comparisons.append(dict(index=index,distance_m=distance,yaw_error_rad=yaw,pose=asdict(pose)))
        comparisons.sort(key=lambda c:(c['distance_m']/0.2+c['yaw_error_rad']/0.2))
        route=astar(snapshot,start,requested['position_m'],clearance,bounds,safe=safe)
        rows.append(dict(goal_index=i,time_s=time,source_frame=frame['stamp']['sequence'],map_revision=snapshot.revision,
            requested=requested,requested_route_status=route.status,details=details,
            exact_present=any(c['distance_m']<1e-6 and c['yaw_error_rad']<1e-6 for c in comparisons),
            within_arrival_tolerance=any(c['distance_m']<.2 and c['yaw_error_rad']<.2 for c in comparisons),
            same_position_present=any(c['distance_m']<1e-6 for c in comparisons),nearest=comparisons[:4],
            batch=asdict(batch)))
    sources=[Path(__file__),ROOT/'training/racer_rmappo/active_observation.py',ROOT/'training/racer_rmappo/exploration_planning.py',ROOT/'training/racer_rmappo/panoramic_observation.py']
    return dict(scope=__doc__,source_run=str(run.resolve()),max_views=max_views,max_positions=max_positions,selection=selection,
        candidate_generator_knows_future_depth=False,goals_audited=len(rows),exact_present=sum(r['exact_present'] for r in rows),
        within_arrival_tolerance=sum(r['within_arrival_tolerance'] for r in rows),rows=rows,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--selection',choices=('weighted_coverage_v1','spatial_panorama_v1'));parser.add_argument('--max-views',type=int);parser.add_argument('--max-positions',type=int)
    args=parser.parse_args();result=audit(args.run,args.max_views,args.max_positions,args.selection)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    for row in result['rows']:print(json.dumps({k:v for k,v in row.items() if k not in ('batch','details','nearest')}))

if __name__=='__main__':main()
