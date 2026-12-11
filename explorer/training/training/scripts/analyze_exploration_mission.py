#!/usr/bin/env python3
"""Audit observed-map reachability and profiling without querying scene truth."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE
from racer_rmappo.exploration_planning import clearance_mask,_reachable
from racer_rmappo.native_trajectory import VehicleLimits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    args=parser.parse_args();report=json.loads(args.report.read_text())
    limits=VehicleLimits.from_config(report['vehicle'])
    clearance=limits.obstacle_center_distance+report['task_config']['planning']['tracking_margin_m']
    bounds=(report['config']['scene']['flight_bounds_min_m'],report['config']['scene']['flight_bounds_max_m'])
    results=[]
    for name,position in [('initial_map.npz',report['frames'][0]['position_m']),
                          ('final_map.npz',report['trace'][-1]['position_m'])]:
        data=np.load(args.report.parent/name)
        spec=MapSpec(tuple(data['origin']),tuple(data['state'].shape),float(data['resolution']))
        snapshot=MapSnapshot(spec,'audit',1,0.,data['state'],data['sensor_seen'],data['trusted_launch'])
        safe=clearance_mask(snapshot,clearance,bounds,mode=report['task_config']['planning'].get('clearance_mode','cube'));reachable,_=_reachable(snapshot,safe,position)
        results.append(dict(map=name,safe_voxels=int(safe.sum()),reachable_safe_voxels=len(reachable),
            reachable_safe_voxels_outside_prior=sum(not snapshot.trusted_launch[i] for i in reachable),
            sensor_seen_outside_prior=int((snapshot.sensor_seen&~snapshot.trusted_launch).sum()),
            free_outside_prior_by_height=[dict(z_center_m=float(spec.center((0,0,z))[2]),
                cells=int(((snapshot.state[:,:,z]==FREE)&~snapshot.trusted_launch[:,:,z]).sum()))
                for z in range(spec.shape[2])]))
    result=dict(report=str(args.report),map_audit=results,
                runtime_clearance_mode=report['task_config']['planning'].get('clearance_mode','cube'),
                decision_deadline_s=1/report['task_config']['planning']['decision_hz'],
                actual_decision_wall_s=[d['decision_wall_s'] for d in report['decisions'] if 'decision_wall_s' in d],
                real_time_or_multi_drone_claim=False,
                note='Observed-map reachability only; no unknown cells are changed. A bounded goal budget is not mission completion.')
    output=args.report.parent/'mission_audit.json';output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
