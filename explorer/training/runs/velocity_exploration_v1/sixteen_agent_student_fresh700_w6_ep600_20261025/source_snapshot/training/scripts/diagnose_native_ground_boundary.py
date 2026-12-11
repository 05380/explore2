#!/usr/bin/env python3
"""Compare fusion conventions on identical actual Isaac raycast depth frames.

Static component diagnostic, not a policy evaluation or training result.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):
    sys.path.insert(0,str(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    if (out/'native_ground_boundary.json').exists():
        p.error('use a new diagnostic output directory')
    import yaml
    import torch
    from racer_rmappo.velocity_exploration_contract import resize_pinhole_intrinsics
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[30.,30.,5.],obstacles=[],spawn_position_m=[0.,0.,1.5])
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],320,180)
    isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.isaac_vector_swarm_probe import IsaacVectorSwarmProbe,central_spawn_grid
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap,FREE,OCCUPIED
    probe=None;code=2
    try:
        probe=IsaacVectorSwarmProbe(isaac,VehicleLimits.from_config(vehicle),1,
            central_spawn_grid(3,spacing_m=2.,altitude_m=1.5),world_obstacles=[[]],
            enable_depth=True,depth_backend='raycast')
        state=probe.state(local=True)
        raw=probe.capture_depth(1)['distance_to_image_plane']
        results=[]
        arrays={}
        for epsilon in (0.,.0001):
            mapper=GpuObservedSwarmMap(1,3,isaac['camera'],size_m=(30.,30.,5.),
                responsibility_grid=(1,3),hit_surface_epsilon_m=epsilon,device='cuda:0')
            for _ in range(3):mapper.fuse(raw,state[...,:3],state[...,3:7])
            classified=mapper.state[0]
            result=dict(epsilon_m=epsilon,bottom_free_voxels=int((classified[0]==FREE).sum()),
                bottom_occupied_voxels=int((classified[0]==OCCUPIED).sum()),
                all_occupied_voxels=int((classified==OCCUPIED).sum()))
            results.append(result)
            arrays['legacy' if epsilon==0 else 'surface_inside']=classified.cpu().numpy()
        assert results[0]['bottom_occupied_voxels']>0
        assert results[1]['all_occupied_voxels']==0
        assert results[1]['bottom_free_voxels']>results[0]['bottom_free_voxels']
        import numpy as np
        np.savez_compressed(out/'native_ground_boundary.maps.npz',**arrays)
        report=dict(passed=True,scope='Actual Isaac static flat-floor depth; component diagnostic, not a policy performance test.',
            depth_backend='warp_static_mesh',scene='30 x 30 x 5 m; floor top z=0, no other obstacles',
            same_depth_and_pose_for_both=True,results=results,pose=state.cpu().tolist(),
            reference_domain_unchanged='z=[0,5), voxel centres z=0.25,...,4.75; no denominator removal')
        (out/'native_ground_boundary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        code=0
    finally:
        if probe is not None:probe.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':main()
