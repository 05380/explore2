#!/usr/bin/env python3
"""Replay native recorded depth at another voxel size; no synthetic observations.

This is software replay for choosing a native experiment. It does not prove
that a vehicle can autonomously acquire these teleported-view observations.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
from racer_rmappo.exploration_planning import clearance_mask,_reachable
from racer_rmappo.native_trajectory import VehicleLimits


def audit(directory,resolution):
    r=json.loads((directory/'report.json').read_text());task=r['task_config'];mc=task['map'];sc=task['sensor'];pc=task['planning']
    ratio=mc['resolution']/resolution;shape=tuple(int(round(n*ratio)) for n in mc['shape'])
    if not np.allclose(np.asarray(shape)*resolution,np.asarray(mc['shape'])*mc['resolution']):raise ValueError('resolution must preserve map extent')
    spec=MapSpec(tuple(mc['origin']),shape,resolution,mc['frame_id'])
    mapper=ObservedVoxelMap(spec,r['frames'][0]['stamp']['episode_id'])
    mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m'])
    required=VehicleLimits.from_config(r['vehicle']).obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    start=r['frames'][0]['position_m'];start_wall=time.perf_counter()
    before=mapper.snapshot();initial,_=_reachable(before,clearance_mask(before,required,bounds,mode=pc['clearance_mode']),start)
    for frame in r['frames']:
        with np.load(directory/frame['depth_evidence_path']) as d:
            mapper.fuse(d['depth'],d['position'],d['orientation_wxyz'],r['config']['camera'],FrameStamp(**frame['stamp']),kind=sc['kind'],stride=sc['pixel_stride'])
    snap=mapper.snapshot();safe=clearance_mask(snap,required,bounds,mode=pc['clearance_mode'])
    reach,_=_reachable(snap,safe,start)
    result=dict(scope=__doc__,resolution_m=resolution,frames_replayed=len(r['frames']),initial_prior_safe_nodes=len(initial),
        final_safe_nodes=len(reach),safe_node_volume_m3=len(reach)*resolution**3,
        initial_safe_node_volume_m3=len(initial)*resolution**3,
        reachable_outside_prior=sum(not snap.trusted_launch[c] for c in reach),
        max_reachable_center_excursion_m=max((float(np.linalg.norm(spec.center(c)-start)) for c in reach),default=0.),
        world_extent_unchanged=True,clearance_unchanged_m=required,wall_s=time.perf_counter()-start_wall)
    key=str(resolution).replace('.','p')
    np.savez_compressed(directory/f'diagnostic_replay_{key}.npz',state=snap.state,sensor_seen=snap.sensor_seen,trusted_launch=snap.trusted_launch,origin=spec.origin,resolution=resolution)
    (directory/f'resolution_{key}_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--resolution',type=float,default=.25);a=p.parse_args();audit(a.directory,a.resolution)
