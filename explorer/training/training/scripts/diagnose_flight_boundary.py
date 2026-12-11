#!/usr/bin/env python3
"""Replay a boundary-turn defect on its exact captured map, optionally in Isaac.

Native mode is a controlled initial-state fixture, not resumed physics, sensor
exploration, a PPO rollout or learning evidence. It executes the newly certified
trajectory in four isolated worlds using the actual controller/PhysX.
"""
import argparse,hashlib,json,math,sys,traceback
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(p))


def replay(fixture):
    from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
    from racer_rmappo.exploration_planning import Route
    from racer_rmappo.native_trajectory import VehicleLimits,BSplineTrajectory,certify_flight_bounds,plan_bspline,basis_matrix
    m=json.loads(fixture.with_suffix('.json').read_text());mc=m['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(fixture.with_suffix('.npz')) as d:snap=MapSnapshot(spec,m['episode_id'],m['map_revision'],m['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text());limits=VehicleLimits.from_config(vehicle)
    q=m['original_trajectory'];old=BSplineTrajectory(q['knots'],q['position_controls'],q['yaw_controls'],q['start_time_s'])
    fixed,certificate=plan_bspline(snap,Route(**m['route']),limits,start_yaw=m['state']['yaw_rad'],goal_yaw=q['yaw_controls'][-1],
        start_time=m['time_s'],velocity=m['state']['linear_velocity_mps'],tracking_margin=m['tracking_margin'],
        acceleration_fraction=m['acceleration_fraction'],flight_bounds=m.get('reference_flight_bounds',m['flight_bounds']))
    old_certificate=certify_flight_bounds(old,m.get('reference_flight_bounds',m['flight_bounds']))
    checks=dict(old_unsafe_hull_rejected=not old_certificate['passed'],new_plan_certified=fixed is not None and certificate['passed'])
    result=dict(checks=checks,original_bound_certificate=old_certificate,new_certificate=certificate,
        source_frame=m['source_frame'],source_frame_sha256=m['source_frame_sha256'],map_revision=m['map_revision'],
        new_trajectory=fixed.to_dict() if fixed else None)
    if fixed:
        for name,t in (('old',old),('new',fixed)):
            points=basis_matrix(t.knots,5,np.linspace(0,t.duration,20001))@t.positions
            result[name+'_sampled_max_y_m']=float(points[:,1].max())
            result[name+'_sampled_max_x_m']=float(points[:,0].max())
        checks['continuous_start_preserved']=bool(np.allclose(fixed.sample(fixed.start_time).velocity,m['state']['linear_velocity_mps'],atol=1e-8,rtol=0))
    return m,fixed,limits,result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--native',action='store_true')
    p.add_argument('--fixture',type=Path,default=ROOT/'training/tests/fixtures/flight_boundary_turn');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    app=probe=None;code=2;report=dict(scope=__doc__,passed=False,checks={},ppo_updates=0,native=a.native)
    if a.native:
        from omni.isaac.kit import SimulationApp
        app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    try:
        m,t,limits,result=replay(a.fixture);report.update(result)
        if t is None:raise RuntimeError('historical turn could not be replanned inside flight bounds')
        if a.native:
            import torch
            from racer_rmappo.native_trajectory import BSplineTrajectory
            from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
            cfg=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion_isaac.yaml').read_text())
            task=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion.yaml').read_text())
            cfg['scene']['obstacles']=task['scene_override']['obstacles'];cfg['scene']['spawn_position_m']=m['state']['position_m']
            probe=IsaacVectorProbe(cfg,limits,4);probe.synchronize_joint_reset()
            ids=torch.arange(4,device=probe.device);state=m['state']
            orientation=torch.tensor(state['orientation_wxyz'],device=probe.device,dtype=torch.float32).reshape(1,1,4).expand(4,1,4).clone()
            velocity=torch.tensor(state['linear_velocity_mps']+state['angular_velocity_rps'],device=probe.device,dtype=torch.float32).reshape(1,1,6).expand(4,1,6).clone()
            probe.drone.set_world_poses((probe.spawn+probe.origins)[:,None,:],orientation,env_indices=ids)
            probe.drone.set_velocities(velocity,env_indices=ids);probe.sim._physics_sim_view.flush()
            start=probe.timing.physics_time_s
            trajectories=[BSplineTrajectory(t.knots,t.positions,t.yaws,start,drone_id=name) for name in probe.ids]
            rows=[]
            for k in range(math.ceil((t.duration+2)*probe.control_hz)):
                for i,s in enumerate(probe.step_trajectories(trajectories)):rows.append(dict(s,world=i))
            (a.output/'native_trace.json').write_text(json.dumps(rows)+'\n')
            subs=[s for r in rows for s in r['substeps']];positions=np.array([s['position_m'] for s in subs]);vel=np.array([s['velocity_mps'] for s in subs])
            acceleration=max(s['acceleration_mps2'] for s in subs);yaw=max(s['yaw_rate_rps'] for s in subs);error=max(s['tracking_error_m'] for s in subs)
            gaps=positions[:,2]-limits.radius
            for obstacle in cfg['scene']['obstacles']:
                delta=np.maximum(np.abs(positions-np.array(obstacle['position_m']))-np.array(obstacle['size_m'])/2,0.)
                gaps=np.minimum(gaps,np.linalg.norm(delta,axis=1)-limits.radius)
            report['metrics']=dict(max_actual_x_m=float(positions[:,0].max()),max_actual_y_m=float(positions[:,1].max()),max_tracking_error_m=error,max_speed_mps=float(np.linalg.norm(vel,axis=1).max()),
                max_acceleration_mps2=acceleration,max_yaw_rate_rps=yaw,min_obstacle_surface_gap_m=float(gaps.min()))
            report['checks'].update(actual_bounds=all(not r['out_of_bounds'] for r in rows) and bool(np.all(positions>=np.asarray(m['flight_bounds'][0])) and np.all(positions<=np.asarray(m['flight_bounds'][1]))),no_collision=all(not r['collision'] for r in rows),finite=all(r['finite'] for r in rows),
                tracking=error<=m['tracking_margin'],speed=float(np.linalg.norm(vel,axis=1).max())<=limits.speed,
                vertical=float(vel[:,2].max())<=limits.ascent and float(-vel[:,2].min())<=limits.descent,
                acceleration=acceleration<=limits.acceleration,yaw_rate=yaw<=limits.yaw_rate,obstacle_gap=float(gaps.min())>=limits.obstacle_gap,
                all_four_worlds_executed={r['world'] for r in rows}==set(range(4)),physics_timing=probe.timing.report()['valid'])
            report['physics_timing']=probe.timing.report()
        report['passed']=all(report['checks'].values());code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'training/racer_rmappo').glob('*.py'))]}
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],checks=report['checks'],metrics=report.get('metrics'))),flush=True)
        if probe:probe.close()
        if app:
            from racer_rmappo.isaac_runtime import close_simulation_app_safely
            close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)
    return code


if __name__=='__main__':raise SystemExit(main())
