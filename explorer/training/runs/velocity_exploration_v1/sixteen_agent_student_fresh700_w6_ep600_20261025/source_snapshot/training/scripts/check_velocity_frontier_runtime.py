#!/usr/bin/env python3
"""One finite native integration check; no optimizer updates or reward comparisons."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
for entry in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(entry))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch,yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    cfg=load_velocity_exploration_config(args.config)
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1
    isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],*cfg['camera']['simulation_render_resolution'])
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261200
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    app=create_isolated_simulation_app(args.output.parent/'isaac_runtime',role='runtime_check')
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    backend=None;exit_code=2
    try:
        backend=VelocityExplorationIsaacBackend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=2)
        observation,critic=backend.reset();reference=backend.viewpoint_reference
        assert observation['ego'].shape==(2,2,21)
        assert observation['local_map'].shape==(2,2,6,8,32,32)
        normalized=cfg['observation'].get('critic_state_version')=='normalized_position_v2'
        if normalized:
            assert critic['agent_state'].shape==(2,2,40)
            assert ((critic['agent_state'][...,33]>=0)&(critic['agent_state'][...,33]<=1)).all()
            state=backend.probe.state(local=True)
            torch.testing.assert_close(critic['agent_state'][...,34:36],state[...,:2]/75.)
        kinds=set();started=time.monotonic();collisions=0;smooth_checks=0
        previous=torch.zeros(2,2,4,device=backend.device)
        for step in range(400):
            action=torch.zeros_like(previous)
            action[...,3]=.5 if step%80<40 else -.5
            if step>=80:action[...,0]=.15
            observation,_,reward,done,info=backend.step(action)
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(v).all() for v in observation.values())
            expected=-cfg['reward']['action_delta_weight']*(action-previous).square().sum(-1)
            torch.testing.assert_close(info['reward_components']['action_smoothness'],expected)
            previous.copy_(action);previous[done]=0
            smooth_checks+=1;kinds.update(reference.kind.flatten().tolist())
            collisions+=int(info['collision'].any(-1).sum())
            active=reference.motion_valid
            assert ((reference.positions[active]>=reference.reference_lower)&
                    (reference.positions[active]<=reference.reference_upper)).all()
        # Exercise the global device-to-CPU route path on the real fused map too.
        reference._transfer_references(backend.probe.state(local=True),torch.tensor([0,1],device=backend.device),
            torch.tensor([0,0],device=backend.device),backend.scheduler.active_region[:,0])
        reference.failure_until[0].fill_(5000)
        if hasattr(reference,'destination_cold_until'):
            reference.destination_cold_until[0].fill_(5000)
            reference.destination_retired[0].fill_(4)
        other={k:v[1].clone() for k,v in vars(reference).items()
               if isinstance(v,torch.Tensor) and v.shape[:2]==(2,2)}
        before_steps=backend.episodes.steps[1].clone()
        cleanup=getattr(backend,'patch_cleanup',None)
        cleanup_other=None
        if cleanup is not None:
            cleanup.cold_until[0].fill_(5000);cleanup.retired[0].fill_(4)
            cleanup_other={k:v[1].clone() for k,v in vars(cleanup).items() if isinstance(v,torch.Tensor)}
        backend.episodes.steps[0]=cfg['timing']['episode_steps']-1
        _,_,_,done,_=backend.step(torch.zeros_like(previous))
        assert done.tolist()==[True,False]
        assert backend.episodes.steps[0]==0 and backend.episodes.steps[1]==before_steps+1
        assert not reference.failure_until[0].any()
        if hasattr(reference,'destination_cold_until'):
            assert not reference.destination_cold_until[0].any()
            assert not reference.destination_retired[0].any()
        for name,value in other.items():torch.testing.assert_close(getattr(reference,name)[1],value,rtol=0,atol=0)
        if cleanup is not None:
            assert not cleanup.cold_until[0].any() and not cleanup.retired[0].any()
            for name,value in cleanup_other.items():torch.testing.assert_close(getattr(cleanup,name)[1],value,rtol=0,atol=0)
        result=dict(passed=True,worlds=2,agents_per_world=2,policy_steps=401,simulation_seconds=40.1,
            episode_seconds=cfg['timing']['episode_seconds'],optimizer_updates=0,observed_reference_kinds=sorted(kinds),
            finite_observations=True,boundary_input_shapes_checked=True,safe_reference_bounds_checked=True,
            independent_reset_checked=True,global_observed_map_search_exercised=True,
            normalized_critic_and_position_checked=normalized,
            cleanup_state_reset_checked=cleanup is not None,
            action_smoothness_checks=smooth_checks,collision_events=collisions,wall_seconds=time.monotonic()-started)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
        print('FRONTIER_RUNTIME_CHECK',json.dumps(result),flush=True);exit_code=0
    finally:
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=exit_code)


if __name__=='__main__':main()
