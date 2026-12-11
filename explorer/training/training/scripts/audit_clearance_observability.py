#!/usr/bin/env python3
"""Offline attribution of unknown clearance support, never a planning input.

A point-sampled Euclidean graph is ONLY diagnostic; edges are not certified.
No changed map/geometry mask is saved for the live policy to consume.
"""
import argparse,itertools,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,OCCUPIED,UNKNOWN
from racer_rmappo.exploration_planning import clearance_mask,_reachable
from racer_rmappo.active_observation import missing_clearance_support
from racer_rmappo.native_trajectory import VehicleLimits


def alternative_mask(snapshot,required,bounds,whole_voxel):
    res=snapshot.spec.resolution;radius=math.ceil(required/res)
    free=snapshot.state==FREE;padded=np.pad(free,radius,constant_values=False)
    safe=np.ones_like(free)
    for delta in itertools.product(range(-radius,radius+1),repeat=3):
        distance=np.linalg.norm(np.maximum(np.abs(delta)-(1. if whole_voxel else .5),0)*res)
        if distance<required:
            safe &= padded[tuple(slice(d+radius,d+radius+n) for d,n in zip(delta,free.shape))]
    for axis in range(3):
        centers=snapshot.spec.origin[axis]+(np.arange(free.shape[axis])+.5)*res
        shape=[1,1,1];shape[axis]=free.shape[axis]
        safe &= ((centers>=bounds[0][axis])&(centers<=bounds[1][axis])).reshape(shape)
    return safe


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();report=json.loads(args.report.read_text())
    cfg=report['config'];task=report['task_config'];limits=VehicleLimits.from_config(report['vehicle'])
    required=limits.obstacle_center_distance+task['planning']['tracking_margin_m']
    bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m'])
    audits=[]
    for name,position in [('initial_map.npz',report['frames'][0]['position_m']),('final_map.npz',report['trace'][-1]['position_m'])]:
        d=np.load(args.report.parent/name)
        spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
        snap=MapSnapshot(spec,'audit',1,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
        cube=clearance_mask(snap,required,bounds)
        mode=task['planning'].get('clearance_mode','cube')
        runtime=clearance_mask(snap,required,bounds,mode=mode)
        masks={'whole_voxel_cube':cube,
            'whole_voxel_euclidean':clearance_mask(snap,required,bounds,mode='whole_voxel_euclidean'),
            'point_center_euclidean_UNCERTIFIED_EDGES':alternative_mask(snap,required,bounds,False)}
        result={'map':name,'runtime_clearance_mode':mode,'graphs':{}}
        for label,safe in masks.items():
            reach,_=_reachable(snap,safe,position)
            result['graphs'][label]=dict(safe_cells=int(safe.sum()),reachable_cells=len(reach),
                reachable_outside_prior=sum(not snap.trusted_launch[c] for c in reach))
        weights,_,_,eligible=missing_clearance_support(snap,runtime,position,required,bounds,clearance_mode=mode)
        result.update(unknown_clearance_support_cells=len(weights),potential_expansion_cells=eligible,
            missing_support_by_height=[dict(z_m=float(spec.center((0,0,z))[2]),count=sum(c[2]==z for c in weights)) for z in range(spec.shape[2])])
        audits.append(result)
    data=dict(required_clearance_m=required,map_modified=False,policy_uses_this_output=False,
              point_graph_is_not_a_safe_route=True,audits=audits)
    output=args.report.parent/'clearance_observability.json';output.write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))


if __name__=='__main__':main()
