#!/usr/bin/env python3
"""Isaac execution regression using an archived observed map and reference.

A fresh drone settles at the reference start, flies the archived spline, then
requests WAIT. This is not historical state replay, autonomous exploration,
live mapping validation, PPO evaluation, or training data.
"""
import argparse,gc,hashlib,json,math,sys,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(p))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--expect',choices=('abort','hold'),required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import yaml
    m=json.loads(a.fixture.read_text());cfg=yaml.safe_load(a.config.read_text())
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe=None;code=1;report=dict(passed=False,scope=__doc__,checks={},trace=[],events=[],plans=[])
    try:
        import numpy as np
        from racer_rmappo.isaac_single_env import IsaacSingleDroneProbe
        from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
        from racer_rmappo.native_trajectory import VehicleLimits,BSplineTrajectory,ObservedMapGeometry,certify_trajectory
        from racer_rmappo.candidate_env import CandidateEnv,actual_dynamics_violation
        limits=VehicleLimits.from_config(m['vehicle']);mc=m['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        with np.load(a.fixture.with_suffix('.npz')) as d:
            snap=MapSnapshot(spec,m['episode_id'],m['map_revision'],m['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
        t=m['previous_trajectory'];geometry=ObservedMapGeometry(snap)
        cfg['scene']['spawn_position_m']=t['position_controls'][0]
        cfg['drone']['collision_box_size_m']=list(limits.dimensions_m)
        cfg['control'].update(max_speed_mps=limits.speed,max_acceleration_mps2=limits.acceleration,max_yaw_rate_rps=limits.yaw_rate)
        probe=IsaacSingleDroneProbe(cfg,render=False);probe.render_on_step=False
        probe.consume_initial_reset_telemetry();probe.synchronize_pose_to_renderer(1)
        def reference(positions,yaws):
            return BSplineTrajectory(t['knots'],positions,yaws,probe.timing.physics_time_s,
                drone_id=t['drone_id'],trajectory_id=t['trajectory_id'],episode_id=snap.episode_id,
                map_revision=snap.revision,frame_id=spec.frame_id)
        hold=reference([t['position_controls'][0]]*len(t['position_controls']),[t['yaw_controls'][0]]*len(t['yaw_controls']))
        assert certify_trajectory(hold,geometry,limits,tracking_margin=.15)['passed']
        for _ in range(100):probe.step_trajectory(hold,limits)
        trajectory=reference(t['position_controls'],t['yaw_controls'])
        certificate=certify_trajectory(trajectory,geometry,limits,tracking_margin=.15)
        report['reference_certificate']=certificate;assert certificate['passed']
        def advance(phase):
            state=probe.step_trajectory(trajectory,limits)
            report['trace'].append(dict(state,phase=phase));return state
        for _ in range(round(trajectory.duration*probe.control_hz)):state=advance('archived_reference')
        env=CandidateEnv.__new__(CandidateEnv);env.probe=probe;env.state=state;env.trajectory=trajectory
        env.mapper=SimpleNamespace(snapshot=lambda:snap,revision=snap.revision,episode_id=snap.episode_id)
        env.pc=m['planning'];env.margin=.15;env.clearance=limits.obstacle_center_distance+.15
        env.limits=limits;env.mode='EXECUTING';env.active=object();env.report=report
        env.failure=None;env.drone_id=t['drone_id'];env.safety_overrides=0
        def finish(reason):env.active=None;report['canceled_goal_reason']=reason
        env._finish_active=finish
        report['request']=dict(time_s=env.now,reference_end_time_s=trajectory.end_time,position_m=state['position_m'],
            speed_mps=state['speed_mps'],tracking_error_m=math.dist(state['position_m'],trajectory.sample(env.now).position))
        ok=env._brake('WAIT');report['wait_accepted']=ok;report['failure']=env.failure
        if ok:
            assert env.trajectory is trajectory
            for _ in range(60):
                assert env._revalidate()
                env.state=advance('retained_hold')
        physical=[s for row in report['trace'] for s in row['substeps']]
        gaps=[geometry.clearance(s['position_m'],2.)-limits.radius for s in physical]
        metrics=dict(min_observed_map_gap_m=min(gaps),max_tracking_error_m=max(s['tracking_error_m'] for s in physical),
            max_speed_mps=max(float(np.linalg.norm(s['velocity_mps'])) for s in physical),
            max_acceleration_mps2=max(s['acceleration_mps2'] for s in physical),final_speed_mps=probe.telemetry()['speed_mps'],
            physical_steps=len(physical),held_seconds=3. if ok else 0.)
        report['metrics']=metrics;report['physics_timing']=probe.timing.report()
        report['checks']=dict(reference_certified=certificate['passed'],wait_after_reference_end=env.now>=trajectory.end_time,
            expected_result=(ok and env.active is None and env.failure is None and report['plans'][-1]['certificate'].get('endpoint_hold') is True) if a.expect=='hold' else not ok and env.failure=='NO_SAFE_BRAKE',
            actual_gap=min(gaps)>=limits.obstacle_gap,tracking=metrics['max_tracking_error_m']<=.15,
            actual_dynamics=actual_dynamics_violation(physical,limits) is None,
            no_collision_or_oob=all(r['finite'] and not r['collision'] and not r['out_of_bounds'] for r in report['trace']),
            timing=report['physics_timing']['valid'],settled_after_wait=metrics['final_speed_mps']<.1 if ok else True)
        report['passed']=all(report['checks'].values());code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        report['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            (Path(__file__),a.fixture,a.fixture.with_suffix('.npz'),a.config,ROOT/'training/racer_rmappo/candidate_env.py',ROOT/'training/racer_rmappo/native_trajectory.py')}
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('ENDPOINT_WAIT_RESULT='+str(report['passed']),flush=True)
        if probe:probe.close()
        probe=None;gc.collect();close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)
    return code


if __name__=='__main__':raise SystemExit(main())
