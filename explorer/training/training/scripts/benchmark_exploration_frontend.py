#!/usr/bin/env python3
"""Serial 1/2/4-agent CPU replay of a saved map, NOT native swarm validation."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import generate_candidates
from racer_rmappo.exploration_mission import rank_candidates
from racer_rmappo.native_trajectory import VehicleLimits


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();r=json.loads(args.report.read_text());data=np.load(args.report.parent/'final_map.npz')
    spec=MapSpec(tuple(data['origin']),tuple(data['state'].shape),float(data['resolution']))
    snapshot=MapSnapshot(spec,'cpu_replay',1,0.,data['state'],data['sensor_seen'],data['trusted_launch'])
    pc=r['task_config']['planning'];limits=VehicleLimits.from_config(r['vehicle'])
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    poses=[g['pose'] for g in r['goals'] if g['completed']][-4:];records=[]
    for n in (1,2,4):
        rows=[];start=time.perf_counter()
        for i in range(n):
            pose=poses[i%len(poses)];begin=time.perf_counter()
            batch=generate_candidates(snapshot,pose['position_m'],drone_id=f'replay_{i}',slots=pc['slots'],
                clearance_m=limits.obstacle_center_distance+pc['tracking_margin_m'],bounds=bounds,
                local_route_m=pc['local_route_m'],standoff_m=pc['frontier_standoff_m'],camera=r['config']['camera'])
            candidate_time=time.perf_counter()-begin;begin=time.perf_counter()
            ranked=rank_candidates(snapshot,batch,pose['position_m'],pose['yaw_rad'],r['config']['camera'],[],0.,limits)
            rows.append(dict(drone_id=f'replay_{i}',candidate_wall_s=candidate_time,
                ranking_wall_s=time.perf_counter()-begin,valid_slots=sum(p is not None for p in batch.slots),ranked_slots=len(ranked)))
        records.append(dict(agents=n,serial_wall_s=time.perf_counter()-start,per_agent=rows))
    result=dict(scope='CPU serial frontend replay on one saved observed map',source_report=str(args.report),
        native_swarm_test=False,includes_physics_rendering_mapping_communication=False,records=records)
    output=args.report.parent/'frontend_cpu_scaling.json';output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
