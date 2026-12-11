#!/usr/bin/env python3
"""Explain routing blockage from an audited observed map, without scene truth.

This is read-only diagnosis. Unknown support is never promoted to free.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,_reachable,NEIGHBORS
from racer_rmappo.native_trajectory import VehicleLimits


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(directory):
    report=json.loads((directory/'report.json').read_text())
    gate=json.loads((directory/'evaluation_gate.json').read_text())
    if not gate['passed'] or gate['report_sha256']!=sha(directory/'report.json'):
        raise ValueError('completed independent evaluation audit required')
    task=report['task_config'];limits=VehicleLimits.from_config(report['vehicle'])
    clearance=limits.obstacle_center_distance+task['planning']['tracking_margin_m']
    mode=task['planning']['clearance_mode'];bounds=(report['config']['scene']['flight_bounds_min_m'],report['config']['scene']['flight_bounds_max_m'])
    position=report['trace'][-1]['position_m'];last=report['frames'][-1]
    with np.load(directory/last['depth_evidence_path']) as data:
        spec=MapSpec(tuple(data['origin']),tuple(data['state_after'].shape),float(data['resolution']))
        snapshot=MapSnapshot(spec,last['stamp']['episode_id'],int(data['map_revision_after']),float(data['time_s']),data['state_after'].copy(),data['sensor_seen_after'].copy(),data['trusted_launch'].copy())
    safe=clearance_mask(snapshot,clearance,bounds,mode)
    parents,_=_reachable(snapshot,safe,position,start_clearance_m=clearance if task['planning']['continuous_start_recovery'] else None,bounds=bounds)
    offsets=np.asarray(clearance_offsets(spec.resolution,clearance,mode),int)
    fringe={tuple(a+b for a,b in zip(c,d)) for c in parents for d in NEIGHBORS}-set(parents)
    rows=[];reasons=Counter();unknown=set()
    for cell in sorted(fringe):
        if not spec.contains(cell):reasons['outside_map']+=1;continue
        if snapshot.state[cell]!=FREE:
            reasons['center_unknown' if snapshot.state[cell]==UNKNOWN else 'center_occupied']+=1;continue
        if np.any(spec.center(cell)<bounds[0]) or np.any(spec.center(cell)>bounds[1]):reasons['flight_bound']+=1;continue
        indices=np.asarray(cell)+offsets
        if np.any(indices<0) or np.any(indices>=spec.shape):reasons['envelope_outside_map']+=1;continue
        block=snapshot.state[tuple(indices.T)]
        if np.any(block==OCCUPIED):reasons['envelope_occupied']+=1;continue
        missing=indices[block==UNKNOWN]
        if not len(missing):raise ValueError('adjacent free certificate missing from reachable component')
        reasons['envelope_unknown']+=1;unknown.update(map(tuple,missing.tolist()))
        rows.append(dict(cell=list(cell),center_m=spec.center(cell).tolist(),missing_support_cells=len(missing),
            missing_support_by_z_m=dict(Counter(str(float(spec.center(c)[2])) for c in missing)),
            missing_support_cells_xyz=missing.tolist()))
    initial=np.load(directory/'initial_map.npz')
    initial_known=int(np.count_nonzero(initial['state']!=UNKNOWN));initial.close()
    return dict(directory=str(directory),camera_max_depth_m=report['config']['camera']['max_depth_m'],clearance_m=clearance,
        reachable_cells=len(parents),safe_cells_total=int(safe.sum()),fringe_blockage_counts=dict(reasons),
        unique_missing_support_cells=len(unknown),missing_support_by_z_m=dict(sorted(Counter(str(float(spec.center(c)[2])) for c in unknown).items())),
        currently_known_cells=int(np.count_nonzero(snapshot.state!=UNKNOWN)),initial_known_cells=initial_known,
        observed_support_by_z_m={str(float(spec.origin[2]+(z+.5)*spec.resolution)):int(np.count_nonzero(snapshot.sensor_seen[:,:,z]&~snapshot.trusted_launch[:,:,z])) for z in range(spec.shape[2])},
        easiest_adjacent_extensions=sorted(rows,key=lambda r:(r['missing_support_cells'],r['cell']))[:12],
        source_sha256={n:sha(directory/n) for n in ('report.json','evaluation_gate.json','initial_map.npz',last['depth_evidence_path'])},
        scope='Observed-map routing certificate diagnosis only; a visible voxel center is not a whole-body clearance certificate, and absent routes do not prove every possible sensing trajectory impossible.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=dict(evaluations=[summarize(d) for d in a.directories],script_sha256=sha(Path(__file__)))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('source_sha256','easiest_adjacent_extensions','scope')} for r in result['evaluations']],indent=2))
if __name__=='__main__':main()
