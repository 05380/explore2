#!/usr/bin/env python3
"""Causal reconstruction of task candidate omissions on a recorded rollout.

No Isaac simulation or counterfactual sensor observation is generated here.
Every graph and proposed alternative uses only the last depth frame available
at that decision. This is interface diagnosis, not an alternative flight result.
"""
import argparse,bisect,json,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import CandidateBatch,ObservationPose,clearance_mask,_reachable
from racer_rmappo.region_tasks import TaskGrid,RegionAssignment
from racer_rmappo.native_trajectory import VehicleLimits
from racer_rmappo.task_navigation import augment_task_candidates


def audit(directory,output):
    r=json.loads((directory/'report.json').read_text());task=r['task_config'];mc=task['map'];pc=task['planning']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    grid=TaskGrid(spec,task['region_tasks']['grid_shape'])
    limits=VehicleLimits.from_config(r['vehicle']);clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    rows=[];frames=r['frames'];times=[f['stamp']['time_s'] for f in frames]
    for i,d in enumerate(r['decisions']):
        f=frames[bisect.bisect_right(times,d['time_s']+1e-8)-1]
        with np.load(directory/f['depth_evidence_path']) as x:
            s=MapSnapshot(spec,d['episode_id'],int(x['map_revision_after']),float(x['time_s']),
                          x['state_after'],x['sensor_seen_after'],x['trusted_launch'])
        earlier=[p for p in r['trace'] if p['episode_id']==s.episode_id and p['time_s']<=d['time_s']+1e-8]
        position=earlier[-1]['position_m'] if earlier else r['episodes'][0]['initial_position_m']
        raw=next(v['assignment'] for v in reversed(r['assignments']) if v['assignment']['episode_id']==s.episode_id
            and v['assignment']['issued_time_s']<=d['time_s']+1e-8)
        assignment=RegionAssignment(**dict(raw,task_ids=tuple(raw['task_ids'])))
        b=dict(d['batch']);b['slots']=tuple(ObservationPose(**p) if p else None for p in b['slots']);batch=CandidateBatch(**b)
        safe=clearance_mask(s,clearance,bounds,mode=pc['clearance_mode'])
        new,proposal=augment_task_candidates(s,batch,position,safe,grid,assignment,r['config']['camera'],
            dict(version='task_navigation_v1',slots=16,max_positions=4),clearance_m=clearance,bounds=bounds,
            local_route_m=pc['local_route_m'],continuous_start_recovery=pc.get('continuous_start_recovery',False))
        row=dict(step=i+1,time_s=d['time_s'],frame_time_s=s.time_s,
            reachable_task_cells=proposal['reachable_task_cells'],
            old_inside=sum(p is not None and grid.point_inside(p.position_m,assignment) for p in batch.slots),
            revised_inside=sum(p is not None and grid.point_inside(p.position_m,assignment) for p in new.slots),
            free_choice=bool(any(d['action_mask'][:-2])))
        rows.append(row)
    active=[row for row in rows if row['reachable_task_cells']>0]
    result=dict(scope=__doc__,source=str(directory.resolve()),decisions=len(rows),
        first_reachable_task_step=active[0]['step'] if active else None,
        decisions_with_reachable_task=len(active),
        decisions_with_old_inside=sum(row['old_inside']>0 for row in rows),
        decisions_with_revised_inside=sum(row['revised_inside']>0 for row in rows),
        free_choices_with_reachable_task=sum(row['free_choice'] for row in active),rows=rows)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.directory,a.output)
