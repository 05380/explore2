#!/usr/bin/env python3
"""Native depth/physics gate for pose references; no optimizer or model training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
sys.path.insert(0,str(ROOT/'third_party/OmniDrones'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=400)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import yaml
    import torch
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    cfg=load_velocity_exploration_config(args.config)
    assert cfg['mapping']['reference_mode']=='observed_viewpoint_pose_v1'
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1
    isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],*cfg['camera']['simulation_render_resolution'])
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261023
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    from racer_rmappo.isaac_single_env import quaternion_yaw_wxyz
    from racer_rmappo.velocity_evaluation_pause import PeriodicEvaluationPause,atomic_json,tensor_digest
    from racer_rmappo.observed_viewpoint_reference import wrap_yaw
    backend=None;code=2
    report=dict(passed=False,context='Native 40s stationary yaw-scan structural gate; not learned-policy performance',
        config=str(args.config.resolve()),worlds=2,steps=args.steps,training_started=False)
    try:
        backend=VelocityExplorationIsaacBackend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=2)
        backend.reset();reference=backend.viewpoint_reference
        checks=dict(same_goal_reward_transitions=0,newly_selected_safe_views=0,selective_reference_resets=0,
                    previous_action_reward_checks=0,nonzero_smoothness_transitions=0)
        original_transition=backend.reward.transition
        held={}
        def checked_transition(**kwargs):
            torch.testing.assert_close(kwargs['previous_action'],held['previous_action'],rtol=0,atol=0)
            state=backend.probe.state(local=True)
            expected=torch.linalg.vector_norm(state[...,:2]-held['position'][...,:2],dim=-1)
            torch.testing.assert_close(kwargs['potential_after'].region_distance_m,expected,rtol=1e-5,atol=1e-5)
            height=held['position'][...,2]-state[...,2]
            torch.testing.assert_close(kwargs['potential_after'].reference_height_error_m,height,rtol=1e-5,atol=1e-5)
            bearing=torch.atan2((held['position']-state[...,:3])[...,1],(held['position']-state[...,:3])[...,0])
            yaw_target=torch.where((expected>reference.cfg['reached_distance_m'])&held['valid'],bearing,held['yaw'])
            yaw_error=wrap_yaw(yaw_target-quaternion_yaw_wxyz(state[...,3:7]))
            torch.testing.assert_close(kwargs['potential_after'].reference_yaw_error_rad,yaw_error,rtol=1e-5,atol=1e-5)
            checks['same_goal_reward_transitions']+=1
            reward,parts=original_transition(**kwargs)
            expected_smooth=-float(cfg['reward']['action_delta_weight'])*(kwargs['action']-held['previous_action']).square().sum(-1)
            torch.testing.assert_close(parts['action_smoothness'],expected_smooth,rtol=0,atol=0)
            checks['previous_action_reward_checks']+=1
            checks['nonzero_smoothness_transitions']+=int((expected_smooth<0).any())
            return reward,parts
        backend.reward.transition=checked_transition
        original_reset=reference.reset_indices
        def checked_reset(ids):
            untouched=[i for i in range(2) if i not in ids]
            before={k:v[untouched].clone() for k,v in vars(reference).items()
                    if isinstance(v,torch.Tensor) and v.shape[:2]==(2,2)}
            original_reset(ids)
            for k,v in before.items():torch.testing.assert_close(getattr(reference,k)[untouched],v,rtol=0,atol=0)
            checks['selective_reference_resets']+=1
        reference.reset_indices=checked_reset
        samples=[];collisions=0;started=time.monotonic()
        for index in range(args.steps):
            if index==args.steps//2:backend.episodes.steps[0]=backend.episodes.episode_steps-1
            held.update(position=reference.positions.clone(),yaw=reference.yaws.clone(),valid=reference.valid.clone(),
                        previous_action=backend.previous_action.clone())
            generation=reference.generation.clone()
            action=torch.zeros(2,2,4,device=backend.device);action[...,3]=.6
            with torch.no_grad():_,_,reward,done,info=backend.step(action)
            assert torch.isfinite(reward).all()
            collisions+=int(info['collision'].any(-1).sum())
            changed=(reference.generation!=generation)&reference.valid
            rows=torch.nonzero(changed,as_tuple=False)
            if len(rows):
                w,a=rows.unbind(-1)
                assert reference._geometry_safe(reference.positions[w,a],backend.probe.state(local=True),w,a).all()
                checks['newly_selected_safe_views']+=len(rows)
            if index%10==0:
                samples.append(dict(time_s=(index+1)/10,valid=reference.valid.cpu().tolist(),
                    position=reference.positions.cpu().tolist(),yaw=reference.yaws.cpu().tolist(),
                    expected_gain=reference.expected_gain.cpu().tolist(),generation=reference.generation.cpu().tolist()))
            if index%100==99:print(json.dumps(dict(step=index+1,checks=checks)),flush=True)
        # Exercise the real resident pause handshake with the reference state present.
        from concurrent.futures import ThreadPoolExecutor
        pause=PeriodicEvaluationPause(args.output/'pause',backend,minimum_free_gib=1.,poll_seconds=.01)
        def responder():
            while not (args.output/'pause/request.json').exists():time.sleep(.01)
            atomic_json(args.output/'pause/response_000000.json',dict(passed=True))
        with ThreadPoolExecutor() as pool:
            future=pool.submit(responder)
            assert pause(args.output/'structural_gate_no_checkpoint.pt',0,())
            future.result(timeout=10)
        assert checks['same_goal_reward_transitions']==args.steps
        assert checks['newly_selected_safe_views']>0, 'native scan never produced a valid observed-map viewpoint'
        assert checks['selective_reference_resets']>0
        assert checks['previous_action_reward_checks']==args.steps and checks['nonzero_smoothness_transitions']>0
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'training/racer_rmappo').glob('*.py')}
        report.update(passed=True,checks=checks,collision_world_events=collisions,
            reference_pause_unchanged=True,wall_seconds=time.monotonic()-started,samples=samples,
            source_sha256=sources,torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
        code=0
    except BaseException:
        report['error']=traceback.format_exc();print(report['error'],flush=True)
    finally:
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)
    return code


if __name__=='__main__':raise SystemExit(main())
