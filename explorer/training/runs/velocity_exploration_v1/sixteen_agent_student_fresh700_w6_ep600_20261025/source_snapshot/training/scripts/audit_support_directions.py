#!/usr/bin/env python3
"""Separate horizontal/vertical fringe requirements on a saved observed map.

Groups can overlap. Missing support for vertical extension is not automatically
required for horizontal exploration. This report does not change policy scores.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,_reachable,NEIGHBORS
from racer_rmappo.active_observation import missing_clearance_support
from racer_rmappo.native_trajectory import VehicleLimits


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('report',type=Path)
    args=parser.parse_args();r=json.loads(args.report.read_text());d=np.load(args.report.parent/'final_map.npz')
    spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
    snap=MapSnapshot(spec,'audit',1,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
    position=r['trace'][-1]['position_m'];limits=VehicleLimits.from_config(r['vehicle'])
    required=limits.obstacle_center_distance+r['task_config']['planning']['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    results=[]
    for mode in ('cube','whole_voxel_euclidean'):
        safe=clearance_mask(snap,required,bounds,mode=mode);reach,_=_reachable(snap,safe,position)
        fringe={}
        for cell in reach:
            for delta in NEIGHBORS:
                nxt=tuple(a+b for a,b in zip(cell,delta))
                if spec.contains(nxt) and not safe[nxt] and snap.state[nxt]==FREE:
                    fringe.setdefault(nxt,set()).add('vertical' if delta[2] else 'horizontal')
        groups={'horizontal':set(),'vertical':set()};eligible=dict.fromkeys(groups,0)
        offsets=np.array(clearance_offsets(spec.resolution,required,mode))
        for cell,axes in fringe.items():
            center=spec.center(cell)
            if np.any(center<bounds[0]) or np.any(center>bounds[1]):continue
            idx=np.array(cell)+offsets
            if np.any(idx<0) or np.any(idx>=spec.shape):continue
            block=snap.state[tuple(idx.T)]
            if np.any(block==OCCUPIED):continue
            missing={tuple(int(x) for x in row) for row in idx[block==UNKNOWN]}
            if not missing:continue
            for axis in axes:groups[axis].update(missing);eligible[axis]+=1
        weights,_,_,_=missing_clearance_support(snap,safe,position,required,bounds,clearance_mode=mode)
        assert groups['horizontal']|groups['vertical']==set(weights)
        results.append(dict(mode=mode,total_support=len(weights),eligible_fringe_by_connection=eligible,
            groups={k:dict(support_cells=len(v),bottom_or_top_cells=sum(c[2] in (0,spec.shape[2]-1) for c in v),
                          by_height=[sum(c[2]==z for c in v) for z in range(spec.shape[2])]) for k,v in groups.items()}))
    output=dict(source_report=str(args.report),runtime_mode=r['task_config']['planning'].get('clearance_mode','cube'),
        map_modified=False,policy_uses_this_output=False,groups_may_overlap=True,audits=results)
    path=args.report.parent/'support_direction_audit.json';path.write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))


if __name__=='__main__':main()
