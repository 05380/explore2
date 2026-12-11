#!/usr/bin/env python3
"""Find remaining horizontal routing gaps in a measured diagnostic view union."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,_reachable,NEIGHBORS
from racer_rmappo.native_trajectory import VehicleLimits


def audit(directory):
    r=json.loads((directory/'report.json').read_text());pc=r['task_config']['planning']
    required=VehicleLimits.from_config(r['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    initial=r['frames'][0]['position_m'];results=[]
    for name in ['initial_map.npz','diagnostic_union_map.npz']:
        with np.load(directory/name) as d:
            spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
            snap=MapSnapshot(spec,'audit',0,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
        safe=clearance_mask(snap,required,bounds,mode=pc['clearance_mode'])
        reachable,_=_reachable(snap,safe,initial)
        offsets=np.asarray(clearance_offsets(spec.resolution,required,pc['clearance_mode']))
        fringe=set()
        for cell in reachable:
            for delta in NEIGHBORS:
                if delta[2]:continue
                c=tuple(a+b for a,b in zip(cell,delta))
                if spec.contains(c) and not safe[c] and snap.state[c]==FREE:fringe.add(c)
        rows=[];support=set()
        for c in sorted(fringe):
            idx=np.asarray(c)+offsets
            if np.any(idx<0) or np.any(idx>=spec.shape):continue
            values=snap.state[tuple(idx.T)]
            if np.any(values==OCCUPIED):continue
            missing=idx[values==UNKNOWN];support.update(map(tuple,missing))
            rows.append(dict(route_cell=list(map(int,c)),center_m=spec.center(c).tolist(),missing_count=len(missing),
                missing_cells=missing.tolist(),missing_centers_m=[spec.center(i).tolist() for i in missing]))
        results.append(dict(map=name,reachable_cells=len(reachable),horizontal_gap_cells=len(support),
            gap_count_by_height={str(round(spec.center((0,0,z))[2],2)):sum(int(c[2]==z) for c in support) for z in range(spec.shape[2])},
            route_extensions=sorted(rows,key=lambda x:x['missing_count'])))
    result=dict(scope=__doc__,map_modified=False,autonomous_union=False,audits=results)
    (directory/'horizontal_support_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in row.items() if k!='route_extensions'} for row in results],indent=2))
    print('smallest remaining extension',json.dumps(results[-1]['route_extensions'][:1]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);audit(p.parse_args().directory)
