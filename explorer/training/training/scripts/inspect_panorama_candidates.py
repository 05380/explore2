#!/usr/bin/env python3
"""Reconstruct geometric candidate feasibility from old observed-map snapshots."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
if not (ROOT/'training/racer_rmappo').is_dir():ROOT=Path(__file__).resolve().parent.parent/'frozen/training'
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import clearance_mask,generate_candidates,astar
from racer_rmappo.active_observation import augment_clearance_views,first_unknown_cells
from racer_rmappo.native_trajectory import VehicleLimits


def inspect(root):
    protocol=json.loads((root/'protocol.json').read_text());parent=Path(protocol['parent'])/'straight__after_greedy'
    r=json.loads((parent/'report.json').read_text());mc=r['task_config']['map'];pc=r['task_config']['planning']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    clearance=VehicleLimits.from_config(r['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    missing=set(map(tuple,protocol['suite']['support_diagnostic']['reference_missing_cells']));results={};sources={}
    for label,index in [('initial',0),('final',480)]:
        path=parent/'depth_frames'/f'frame_{index:05d}.npz'
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as d:
            snap=MapSnapshot(spec,'reconstruction',int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch']);position=d['position'].tolist()
        safe=clearance_mask(snap,clearance,bounds,mode=pc['clearance_mode'])
        batch=generate_candidates(snap,position,slots=64,clearance_m=clearance,bounds=bounds,local_route_m=8.,standoff_m=3.,camera=r['config']['camera'],clearance_mode=pc['clearance_mode'],continuous_start_recovery=True)
        batch,features,audit=augment_clearance_views(snap,batch,position,r['config']['camera'],safe,clearance,[],snap.time_s,
            selection='spatial_panorama_v1',max_views=56,max_positions=8,local_route_m=8.,bounds=bounds,subvoxel_offset_fraction=.48,clearance_mode=pc['clearance_mode'],continuous_start_recovery=True)
        rows=[];covered=set()
        for pose in batch.slots:
            if pose is None:continue
            route=astar(snap,position,pose.position_m,clearance,bounds,safe=safe,continuous_start_recovery=True)
            hits=first_unknown_cells(snap,pose,r['config']['camera'])&missing;covered|=hits
            rows.append(dict(position_m=pose.position_m,yaw_rad=pose.yaw_rad,source=pose.source,route_status=route.status,
                route_length_m=route.length_m,coarse_predicted_reference_hits=[list(c) for c in sorted(hits)]))
        results[label]=dict(candidate_count=len(rows),position_count=len({tuple(p['position_m']) for p in rows}),
            height_levels_m=sorted({round(p['position_m'][2],5) for p in rows}),all_routes_ok=all(p['route_status']=='OK' for p in rows),
            coarse_predicted_missing_coverage=len(covered),candidate_audit=audit,candidates=rows)
    passed=all(c['all_routes_ok'] for c in results.values())
    result=dict(passed=passed,cases=results,source_hashes=sources,scope='Observed-map geometric feasibility and coarse predicted ray hits only. No simulated sensor return, actual support recovery, or native trajectory success is established here.')
    (root/'candidate_reconstruction.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,cases={k:{a:v for a,v in r.items() if a not in ['candidates','candidate_audit']} for k,r in results.items()}),indent=2))
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    raise SystemExit(0 if inspect(p.parse_args().root.resolve()) else 2)
