#!/usr/bin/env python3
"""Execute a training-only observed-map teacher in full Isaac scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):
    sys.path.insert(0,str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/exploration_velocity_three_agent_obstacle_margin_long.yaml')
    parser.add_argument('--teacher-config',type=Path)
    parser.add_argument('--num-worlds',type=int,default=2)
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--layout-seed',type=int,default=20261020)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stop-on-collision',action='store_true')
    args=parser.parse_args()
    if args.steps<1 or args.num_worlds<1 or args.output.exists():
        parser.error('positive steps/worlds and a new output path required')
    args.output=args.output.resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import torch,yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    experiment=load_velocity_exploration_config(args.config)
    settings=yaml.safe_load(args.teacher_config.read_text()) if args.teacher_config else {}
    settings=settings.get('training_teacher',settings)
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1;isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    width,height=experiment['camera']['simulation_render_resolution']
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],width,height)
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=args.layout_seed
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    snapshot=args.output.with_suffix('.source');snapshot.mkdir()
    files=[ROOT/'training/racer_rmappo'/name for name in (
        'observed_viewpoint_teacher.py','gpu_exploration_map.py','velocity_isaac_backend.py','velocity_observation.py',
        'velocity_exploration_reward.py','velocity_reference.py','isaac_vector_swarm_probe.py','velocity_agent_metrics.py')]
    files += [Path(__file__).resolve()]
    manifest={}
    for path in files:
        target=snapshot/path.name;shutil.copy2(path,target)
        manifest[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    (snapshot/'effective_config.json').write_text(json.dumps(dict(experiment=experiment,isaac=isaac,settings=settings,
        layout_seed=args.layout_seed),indent=2)+'\n')
    report=dict(schema='observed_viewpoint_teacher_probe_v1',passed=False,requested_steps=args.steps,
        worlds=args.num_worlds,layout_seed=args.layout_seed,agents_per_world=experiment['scenario']['agents_per_world'],
        depth_source='Warp static mesh depth and Isaac PhysX; not RTX parity validation',
        actor_used=False,teacher_information='depth-fused map, pose, task region, peer state; no scene truth',
        teacher_limitation='fixed-height horizontal route search; full 3D observation map; no vertical viewpoint search',
        source_manifest=manifest)
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    from racer_rmappo.observed_viewpoint_teacher import ObservedViewpointTeacher
    from racer_rmappo.velocity_agent_metrics import PerAgentVelocityMetrics
    from racer_rmappo.velocity_coverage_diagnostics import VelocityCoverageDiagnostics
    backend=None;code=2
    try:
        torch.manual_seed(0)
        backend=VelocityExplorationIsaacBackend(experiment,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=args.num_worlds)
        backend.reset()
        teacher=ObservedViewpointTeacher(backend.mapper,experiment['vehicle'],isaac['camera'],
            policy_hz=experiment['timing']['policy_hz'],gamma_per_second=experiment['ppo']['gamma_per_second'],settings=settings)
        tracker=VelocityCoverageDiagnostics(args.num_worlds,backend.num_agents,10.,snapshot_steps=[args.steps])
        backend.diagnostic_observer=tracker
        per_agent=PerAgentVelocityMetrics(backend.num_agents,backend.device)
        started=time.monotonic();sums={};collisions=obstacle=peers=out_of_bounds=0
        min_obstacle=min_peer=float('inf');max_speed=0.;samples=[]
        for step in range(args.steps):
            state=backend.probe.state(local=True)
            targets=teacher.act(state,backend.scheduler.active_region,step,depth_history=backend.history.depth)
            _,_,reward,done,info=backend.step(targets['actions'])
            shaped,parts=teacher.transition(info)
            per_agent.observe(info)
            terminated=info['terminated']
            contact=terminated & info['collision'].any(-1)
            diameter=float(np.hypot(*experiment['vehicle']['dimensions_m'][:2]))
            obstacle+=int((contact & (info['collision'] & (info['obstacle_clearance_m']<=.15)).any(-1)).sum())
            peers+=int((contact & (info['collision'] & (info['nearest_peer_center_distance_m']-diameter<=.15)).any(-1)).sum())
            collisions+=int(contact.sum());out_of_bounds+=int((terminated & info['out_of_bounds'].any(-1)).sum())
            min_obstacle=min(min_obstacle,float(info['obstacle_clearance_m'].min()))
            min_peer=min(min_peer,float(info['nearest_peer_center_distance_m'].min())-diameter)
            max_speed=max(max_speed,float(torch.linalg.vector_norm(info['velocity_local'],dim=-1).max()))
            for key,value in dict(home_coverage=info['home_coverage'].mean(),reward=reward.mean(),
                teacher_reward=shaped.mean(),mean_body_vx_mps=info['body_velocity_local_mps'][...,0].mean(),
                new_columns=info['team_unique_new_columns'].float().mean(),valid_translation_labels=targets['mask'][...,0].float().mean()).items():
                sums[key]=sums.get(key,0.)+float(value)
            if step%20==0 or bool(done.any()) or step==args.steps-1:
                row=dict(step=step+1,statuses=targets['statuses'],selected_goals=targets['selected_goals'])
                for key in ('position_local','velocity_local','home_coverage','command_body_velocity_mps',
                            'command_yaw_rate_rps','obstacle_clearance_m','nearest_peer_center_distance_m',
                            'episode_ids','episode_steps'):
                    row[key]=info[key].detach().cpu().tolist()
                samples.append(row)
            if (step+1)%100==0:
                print(json.dumps(dict(step=step+1,selected=len([e for e in teacher.events if e['event']=='selected']),
                    collisions=collisions,home_coverage=sums['home_coverage']/(step+1),
                    mean_forward=sums['mean_body_vx_mps']/(step+1))),flush=True)
            if args.stop_on_collision and (collisions or out_of_bounds):
                break
        executed=step+1
        stats=per_agent.report()
        coverage=tracker.report(args.output.with_suffix('.maps.npz'))
        checks=dict(completed_requested_steps=executed==args.steps,no_collisions=collisions==0,no_out_of_bounds=out_of_bounds==0,
            observed_static_clearance_at_least_1m=min_obstacle>=1.,observed_peer_clearance_at_least_1m=min_peer>=1.,
            all_agents_mean_max_radius_above_5m=all(a['mean_max_radius_m']>5. for a in stats['agents']),
            all_agents_forward_mean_positive=all(a['mean_body_vx_mps']>0 for a in stats['agents']),
            actual_viewpoint_observations=any(e['event']=='observed' and e['rewarded'] for e in teacher.events))
        unchanged=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items())
        report.update(passed=True,steps=executed,teacher_settings=teacher.cfg,metrics={**{k:v/executed for k,v in sums.items()},
            'collision_episodes':collisions,'obstacle_collision_episodes':obstacle,'peer_collision_episodes':peers,
            'out_of_bounds_episodes':out_of_bounds,'minimum_obstacle_surface_clearance_m':min_obstacle,
            'minimum_peer_surface_clearance_m':min_peer,'maximum_sampled_speed_mps':max_speed,
            'wall_seconds':time.monotonic()-started},per_agent_metrics=stats,behavior_checks=checks,
            ready_for_imitation=all(checks.values()) and unchanged,source_unchanged=unchanged,
            teacher_timings=teacher.timings,events=teacher.events,trajectory_samples=samples,coverage_diagnostics=coverage,
            flight_model_contract=backend.flight_model_contract)
        code=0
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':
    main()
