#!/usr/bin/env python3
"""Offline analysis of a finite Isaac safe-view sweep; no policy or mapping changes.

A missing cell can be within the camera image yet lack an in-range depth return.
Nearest sampled-pixel statistics diagnose that distinction; they are not a
proof about every continuous pose, every pixel, or every possible flight.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED,rotation_wxyz
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,_reachable,NEIGHBORS
from racer_rmappo.native_trajectory import VehicleLimits


def analyze(directory, min_x_m=.75, output=None):
    report=json.loads((directory/'report.json').read_text())
    if not report.get('teleport_diagnostic'):raise ValueError('requires explicit sensor-only diagnostic')
    task=report['task_config'];mc=task['map'];pc=task['planning'];camera=report['config']['camera']
    if task['sensor']['kind']!='distance_to_image_plane':raise ValueError('pixel diagnosis requires axial depth')
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(directory/'diagnostic_union_map.npz') as data:
        snapshot=MapSnapshot(spec,'diagnostic_only',0,0.,data['state'],data['sensor_seen'],data['trusted_launch'])
    bounds=(report['config']['scene']['flight_bounds_min_m'],report['config']['scene']['flight_bounds_max_m'])
    required=VehicleLimits.from_config(report['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    safe=clearance_mask(snapshot,required,bounds,mode=pc['clearance_mode'])
    parents,_=_reachable(snapshot,safe,task['scene_override']['spawn_position_m'])
    fringe={tuple(np.asarray(c)+delta) for c in parents for delta in NEIGHBORS}-set(parents)
    offsets=np.asarray(clearance_offsets(spec.resolution,required,pc['clearance_mode']))
    rows=[]
    for c in sorted(fringe):
        if not spec.contains(c) or snapshot.state[c]!=FREE or spec.center(c)[0]<=min_x_m:continue
        support=np.asarray(c)+offsets
        if not np.all((support>=0)&(support<spec.shape)):continue
        values=snapshot.state[tuple(support.T)]
        if np.any(values==OCCUPIED):continue
        missing=support[values==UNKNOWN]
        rows.append(dict(cell=list(map(int,c)),center_m=spec.center(c).tolist(),unknown_count=len(missing),unknown_cells=missing.tolist()))
    rows.sort(key=lambda r:(r['unknown_count'],abs(r['center_m'][1])))
    selected=rows[0] if rows else None
    probes=[]
    if selected:
        forward=np.asarray(camera['forward_axis_body'],float);forward/=np.linalg.norm(forward)
        up=np.asarray(camera['up_axis_body'],float);up/=np.linalg.norm(up);right=np.cross(forward,up)
        for c in selected['unknown_cells']:
            point=spec.center(c);counts=Counter();samples=[]
            for frame in report['frames'][1:]:
                rot=rotation_wxyz(frame['orientation_wxyz']);origin=np.asarray(frame['position_m'])+rot@camera['mount_position_body_m']
                local=(point-origin)@rot;axial=float(local@forward)
                if axial<camera['min_depth_m'] or axial>camera['max_depth_m']:continue
                u=camera['fx']*float(local@right)/axial+camera['cx'];v=camera['cy']-camera['fy']*float(local@up)/axial
                if not (0<=u<camera['width'] and 0<=v<camera['height']):continue
                counts['center_in_fov_and_range_views']+=1
                stride=task['sensor']['pixel_stride'];ui=min(int(round(u/stride))*stride,((camera['width']-1)//stride)*stride);vi=min(int(round(v/stride))*stride,((camera['height']-1)//stride)*stride)
                with np.load(directory/frame['depth_evidence_path']) as data:depth=float(data['depth'][vi,ui])
                valid=np.isfinite(depth) and camera['min_depth_m']<=depth<=camera['max_depth_m']
                counts['nearest_sample_valid_return' if valid else 'nearest_sample_no_valid_return']+=1
                if valid:counts['valid_return_before_center' if depth<axial else 'valid_return_at_or_beyond_center']+=1
                samples.append(dict(frame=frame['stamp']['sequence'],pixel=[ui,vi],target_axial_m=axial,depth_m=depth if np.isfinite(depth) else None,valid=bool(valid)))
            probes.append(dict(cell=c,center_m=point.tolist(),counts=dict(counts),samples=samples))
    result=dict(scope=__doc__,native_passed=report['passed'],summary=report['viewpoint_summary'],
        min_fringe_x_m=min_x_m,selected_east_fringe=selected,remaining_unknown_support=probes,all_eligible_east_fringe=rows,
        exhaustive_continuous_observability_proven=False,autonomous_execution_verified=False)
    (output if output is not None else directory/'corridor_sensor_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    return {k:v for k,v in result.items() if k not in ('remaining_unknown_support','all_eligible_east_fringe')} | {'support_pixel_counts':[dict(center_m=r['center_m'],counts=r['counts']) for r in probes]}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--min-x',type=float,default=.75);parser.add_argument('--output',type=Path);args=parser.parse_args()
    print(json.dumps(analyze(args.directory,args.min_x,args.output),indent=2))
