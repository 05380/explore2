#!/usr/bin/env python3
"""Short native failure-injection check, not a model performance evaluation."""
from pathlib import Path
import argparse
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'training', ROOT/'third_party/OmniDrones'):
    sys.path.insert(0,str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    import torch,yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    cfg=load_velocity_exploration_config(args.config)
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261022
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1;isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],*cfg['camera']['simulation_render_resolution'])
    app=create_isolated_simulation_app(args.output_dir/'isaac_runtime',role='survivor_check')
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.velocity_isaac_backend import make_velocity_backend
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.survivor_evaluation import enable_survivor_evaluation
    backend=None;exit_code=2;result={'passed':False,'interface_check_only':True,'controlled_failure_injection':True}
    try:
        torch.manual_seed(0)
        backend=make_velocity_backend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=1,training=False)
        state=enable_survivor_evaluation(backend)
        actor=make_velocity_actor(cfg).to(backend.device).eval()
        checkpoint=torch.load(args.checkpoint,map_location=backend.device,weights_only=True)
        actor.load_state_dict(checkpoint['actor'],strict=True)
        obs,_=backend.reset();hidden=actor.initial_hidden(1,backend.num_agents,backend.device)
        for _ in range(5):
            with torch.no_grad():action,_,_,hidden=actor.step(obs,hidden,deterministic=True)
            obs,_,_,done,info=backend.step(action)
            assert not done.any(), str({k:info[k].cpu().tolist() for k in
                ('agent_alive','collision','out_of_bounds','team_completed','truncated','episode_steps','position_local')})
        before=backend.probe.state(local=True)
        steps=backend.episodes.steps.clone();episode=backend.episodes.episode_ids.clone()
        observed=backend.mapper.state.clone()
        state.elapsed_s=steps/cfg['timing']['policy_hz']
        injected=torch.zeros_like(state.alive);injected[0,4]=True
        state.record(injected,torch.zeros_like(injected),before)
        backend.probe.park_retired_agents()
        keep=state.alive
        torch.testing.assert_close(backend.probe.state(local=True)[keep],before[keep],atol=1.e-6,rtol=0)
        assert torch.equal(backend.mapper.state,observed) and torch.equal(backend.episodes.steps,steps)
        physical_position=backend.probe.drone._view.get_world_poses()[0]
        assert physical_position[0,4,0]>300
        backend.scheduler.update(backend.mapper.region_coverage(),before[...,:3])
        obs,*_=backend._build(backend.probe.state(local=True))
        assert not obs['goal_due'][0,4]
        for a in range(backend.num_agents):
            if a==4:continue
            peer_index=[x for x in range(backend.num_agents) if x!=a].index(4)
            assert not obs['neighbor_valid'][0,a,peer_index]
        for _ in range(25):
            with torch.no_grad():action,_,_,hidden=actor.step(obs,hidden,deterministic=True)
            obs,_,reward,done,info=backend.step(action)
            hidden*=info['agent_alive'][...,None]
            assert not done.any() and info['agent_alive'].sum()==backend.num_agents-1
            assert not info['collision'][0,4] and reward[0,4]==0
            assert info['assigned_new_voxels'][0,4]==0
            assert torch.equal(backend.episodes.episode_ids,episode)
            assert torch.isfinite(reward).all()
        assert backend.episodes.steps.item()==steps.item()+25
        owner=int(backend.scheduler.region_owner[0,4]);assert state.alive[0,owner]
        result.update(passed=True,checkpoint_update=checkpoint['update_index'],surviving_agents=int(state.alive.sum()),
            failed_agent=4,healthy_states_preserved_at_retirement=True,shared_map_preserved_at_retirement=True,
            episode_ids_preserved=True,continuing_steps=25,failed_agent_sensing_disabled=True,
            failed_agent_neighbor_masked=True,orphan_region_owner=owner,expert_pose_provider_active=backend.pose_teacher is not None)
        exit_code=0
    except BaseException:
        result['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        (args.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=exit_code)


if __name__=='__main__':main()
