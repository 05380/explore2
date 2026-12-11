#!/usr/bin/env python3
"""Feed identical native depth/poses into two fusion conventions.

The legacy mapper alone supplies policy input. The corrected mapper is a
measurement-only shadow, so observed differences cannot change the flight.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(p))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=600)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():parser.error('output exists')
    import numpy as np
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    cfg=load_velocity_exploration_config(args.config);cfg['mapping']['hit_surface_epsilon_m']=0.
    assert cfg['scenario']['agents_per_world']==3
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261021
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1;isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],*cfg['camera']['simulation_render_resolution'])
    cfg['training']['output_dir']=str(out/'learner')
    source_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
    backend=None;code=2
    try:
        torch.manual_seed(0)
        backend=VelocityExplorationIsaacBackend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=1)
        shadow=deepcopy(backend.mapper);shadow.hit_surface_epsilon_m=.0001
        original_fuse=backend.mapper.fuse;original_reset=backend.mapper.reset_indices
        frames=[];poses=[];quaternions=[];samples=[];last_valid_frames=0

        def fuse(depth,position,quaternion,**kwargs):
            result=original_fuse(depth,position,quaternion,**kwargs)
            shadow.fuse(depth,position,quaternion,**kwargs)
            frames.append(depth.detach().cpu().numpy().copy())
            poses.append(position.detach().cpu().numpy().copy())
            quaternions.append(quaternion.detach().cpu().numpy().copy())
            return result

        def reset(ids):
            original_reset(ids);shadow.reset_indices(ids)

        backend.mapper.fuse=fuse;backend.mapper.reset_indices=reset
        reference=backend.volume_reference.mask
        denominator=reference.sum((2,3)).clamp_min(1)

        def measurement(mapper):
            free=mapper.state==0;correct=free&reference;counts=correct.sum((2,3))
            return dict(coverage=float(correct.sum()/reference.sum()),
                coverage_by_height=(counts/denominator).detach().cpu().tolist()[0],
                correct_free_voxels=int(correct.sum()),false_free_voxels=int((free&~reference).sum()),
                occupied_bottom_voxels=int((mapper.state[:,0]==1).sum()))

        def observe(mapper,info):
            nonlocal last_valid_frames
            step=int(info['episode_steps'][0]);done=bool((info['terminated']|info['truncated']).any())
            last_valid_frames=len(frames)
            if step%10 and not done and step!=args.steps:return
            samples.append(dict(step=step,time_s=step/10.,legacy=measurement(mapper),corrected_shadow=measurement(shadow),
                collision=bool(info['collision'].any()),out_of_bounds=bool(info['out_of_bounds'].any())))
            (out/'progress.json').write_text(json.dumps(dict(status='sampling',step=step,target_steps=args.steps))+'\n')

        backend.diagnostic_observer=observe
        learner=VelocityMAPPOTrainer(cfg,backend);learner.load(args.checkpoint)
        observation,critic=backend.reset();hidden=learner.actor.initial_hidden(1,3,backend.device)
        with torch.no_grad():
            for _ in range(args.steps):
                action,_,_,hidden=learner.actor.step(observation,hidden,deterministic=True)
                observation,critic,reward,done,info=backend.step(action)
                if done.any():break
        assert samples
        np.savez_compressed(out/'matched_depth_and_poses.npz',depth=np.stack(frames[:last_valid_frames]),
            positions=np.stack(poses[:last_valid_frames]),quaternions=np.stack(quaternions[:last_valid_frames]))
        result=dict(passed=True,scope='Matched native depth and camera poses; legacy control only, shadow cannot change actions; short component diagnostic, not a full exploration performance evaluation.',
            checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=source_hash,layout_seed=layout['seed'],agents=3,
            policy_steps=int(info['episode_steps'][0]),fusion_frames=last_valid_frames,training_updates_added=0,
            identical_input_confirmed_by_shared_function_arguments=True,legacy_epsilon=0.,shadow_epsilon=.0001,
            camera=isaac['camera'],samples=samples,final=samples[-1],physics_audit=backend.probe.timing.report(),
            source_checkpoint_unchanged=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==source_hash)
        (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        (out/'progress.json').write_text(json.dumps(dict(status='completed',report=str(out/'report.json')))+'\n')
        print(json.dumps(result['final']),flush=True);code=0
    except BaseException:
        error=traceback.format_exc();(out/'failure.txt').write_text(error);traceback.print_exc()
    finally:
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':main()
