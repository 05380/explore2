#!/usr/bin/env python3
"""Native S2: real depth -> candidates -> A* -> optimized spline -> p/v/a tracking.

Includes a separate candidate PPO smoke-training case; no multi-drone runtime.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):
    sys.path.insert(0,str(path))


def run(args,cfg,task,vehicle):
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=args.headless,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe=None;camera_params=None;code=1
    report=dict(schema='exploration_v3_s2_native',passed=False,case=args.case,
                planner_backend='native_bspline',ros_used=False,ppo_connected=False,
                swarm_runtime_verified=False,config=cfg,task_config=task,vehicle=vehicle,
                frames=[],trace=[],plans=[],events=[],checks={})
    try:
        import numpy as np
        from pxr import Usd,UsdGeom,UsdPhysics
        import omni.usd
        from racer_rmappo.isaac_single_env import IsaacSingleDroneProbe,validate_probe_config
        from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
        from racer_rmappo.exploration_planning import generate_candidates,astar
        from racer_rmappo.native_trajectory import (VehicleLimits,ObservedMapGeometry,plan_bspline,
            plan_braking_trajectory,certify_trajectory)
        limits=VehicleLimits.from_config(vehicle)
        cfg['scene']['spawn_position_m']=task['scene_override']['spawn_position_m']
        cfg['scene']['obstacles']=list(task['scene_override'].get('obstacles',cfg['scene']['obstacles']))+task['scene_override'].get('additional_obstacles',[])
        cfg['drone']['collision_box_size_m']=list(limits.dimensions_m)
        cfg['control']['max_speed_mps']=limits.speed
        cfg['control']['max_acceleration_mps2']=limits.acceleration
        cfg['control']['max_yaw_rate_rps']=limits.yaw_rate
        validate_probe_config(cfg)
        probe=IsaacSingleDroneProbe(cfg,render=not args.headless)
        probe.render_on_step=False
        probe.consume_initial_reset_telemetry()
        telemetry=probe.synchronize_pose_to_renderer(1)
        initial_position=telemetry['position_m']
        stage=omni.usd.get_context().get_stage()
        enabled=[prim for prim in Usd.PrimRange(stage.GetPrimAtPath(probe.drone_root_path))
                 if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
        bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],useExtentsHint=False,ignoreVisibility=True).ComputeRelativeBound(enabled[0],stage.GetPrimAtPath(probe.drone_root_path+'/base_link')).ComputeAlignedRange()
        bbox_size=np.array(bbox.GetSize());bbox_center=np.array((bbox.GetMin()+bbox.GetMax())*.5)
        report['collision_geometry']=dict(probe.collision_geometry_report,enabled_colliders=[str(p.GetPath()) for p in enabled],
                                          body_local_aabb_size_m=bbox_size.tolist(),body_local_center_m=bbox_center.tolist())
        report['checks']['user_collision_proxy_verified']=(len(enabled)==1 and
            np.allclose(bbox_size,limits.dimensions_m,atol=1e-4) and np.linalg.norm(bbox_center)<1e-6)
        # Independent native fixture audit; never passed into the mapper/policy.
        fixture_geometry=[]
        for obstacle in cfg['scene']['obstacles']:
            prim=stage.GetPrimAtPath('/World/P1Obstacles/'+obstacle['name'])
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],
                useExtentsHint=False,ignoreVisibility=True).ComputeWorldBound(prim).ComputeAlignedRange()
            actual_size=np.array(box.GetSize());actual_center=np.array((box.GetMin()+box.GetMax())*.5)
            expected_type={'box':'Cube','sphere':'Sphere','cylinder':'Cylinder'}[obstacle.get('shape','box')]
            verified=(prim.GetTypeName()==expected_type and prim.HasAPI(UsdPhysics.CollisionAPI)
                and bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
                and np.allclose(actual_size,obstacle['size_m'],atol=1e-4)
                and np.allclose(actual_center,obstacle['position_m'],atol=1e-4))
            fixture_geometry.append(dict(name=obstacle['name'],type=prim.GetTypeName(),
                size_m=actual_size.tolist(),position_m=actual_center.tolist(),verified=bool(verified)))
        report['fixture_geometry']=fixture_geometry
        report['checks']['scene_geometry_verified']=all(g['verified'] for g in fixture_geometry)
        if not report['checks']['scene_geometry_verified']:
            raise RuntimeError('native fixture differs from declared geometry')
        print('COLLISION_PROXY='+str(report['collision_geometry']),flush=True)
        if not report['checks']['user_collision_proxy_verified']:
            raise RuntimeError('collision proxy geometry does not match user dimensions')
        if args.case=='proxy_contact':
            # Separate intentional-contact diagnostic
            # is NOT counted as autonomous navigation or exploration evidence.
            # Approach the known fixture with real physics. Repeated tensor
            # teleports before a Direct-GPU step are not a reliable contact test.
            contact_rows=[]
            for i in range(180):
                state,_=probe.step((.7,0.,0.,0.))
                contact_rows.append(dict(step=i+1,position_m=state['position_m'],
                    force_n=state['max_contact_force_n'],collision=state['collision'],finite=state['finite'],
                    geometry_bodies=state['contact_geometry_bodies']))
                if (i+1)%20==0 or state['collision']:
                    print('CONTACT_APPROACH='+str(contact_rows[-1]),flush=True)
                if state['collision'] or not state['finite']:
                    break
            probe.reset()
            clear_rows=[];clear_collision=[]
            for _ in range(30):
                state,_=probe.step((0.,0.,0.,0.))
                clear_rows.append(state['max_contact_force_n'])
                clear_collision.append(state['collision'])
            detected=any(r['collision'] for r in contact_rows)
            cleared=clear_rows[-1]<=probe.contact_threshold and not any(clear_collision[-10:])
            report['contact_probe']=dict(passed=detected and cleared and all(r['finite'] for r in contact_rows),
                detected=detected,cleared_after_reset=cleared,approach=contact_rows,
                max_contact_force_n=max(r['force_n'] for r in contact_rows),final_clear_force_n=clear_rows[-1],last_ten_clear_collisions=clear_collision[-10:])
            report['contact_reporting']=dict(reporter_paths=probe.contact_monitor.reporter_paths,
                body_paths=probe.contact_monitor.body_paths,
                minimum_reported_separation_m=probe.contact_monitor.minimum_reported_separation_m,
                max_reported_impulse=probe.contact_monitor.max_reported_impulse,
                max_accumulated_force_n=probe.contact_monitor.max_accumulated_force_n,
                events=probe.contact_monitor.report_events_seen,points=probe.contact_monitor.report_points_seen,
                actor_pairs=sorted(probe.contact_monitor.report_actor_pairs))
            report['checks']['contact_detected_and_reset_cleared']=report['contact_probe']['passed']
            report['physics_timing']=probe.timing.report()
            report['passed']=bool(all(report['checks'].values()) and report['physics_timing']['valid'])
            code=0 if report['passed'] else 2
            return code
        mc,pc,sc=task['map'],task['planning'],task['sensor']
        if pc.get('continuous_start_recovery',False) and args.case not in ('candidate_ppo','candidate_compare','candidate_sequence','candidate_action_replay','candidate_collector'):
            raise ValueError('continuous start recovery currently requires the candidate environment')
        spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        mapper=ObservedVoxelMap(spec,'native_s2_0',mc.get('classification'))
        lower=np.array(mc['surveyed_launch_min_m']);upper=np.array(mc['surveyed_launch_max_m'])
        # Independent fixture validation of the explicit prior. Never use scene
        # obstacles to populate the map or provide candidate/optimizer features.
        for obstacle in cfg['scene']['obstacles']:
            omin=np.array(obstacle['position_m'])-np.array(obstacle['size_m'])/2
            omax=np.array(obstacle['position_m'])+np.array(obstacle['size_m'])/2
            if np.all(upper>omin) and np.all(lower<omax):
                raise RuntimeError('declared surveyed launch volume intersects fixture obstacle')
        mapper.add_surveyed_launch_box(lower,upper)
        sequence=0
        record_depth=bool(getattr(args,'record_depth',False))
        if record_depth:
            import omni.replicator.core as rep
            camera_params=rep.AnnotatorRegistry.get_annotator('CameraParams',device='cpu')
            camera_params.attach(probe.depth_camera.render_product_path)
            (args.output/'depth_frames').mkdir()
            report['depth_evidence']=dict(enabled=True,scope='diagnostic only; no policy input',
                includes='raw depth, body pose, rendered CameraParams, before/after fusion state')
        def capture(name=None,warmup=1):
            nonlocal sequence
            before=probe.timing.snapshot()
            frames=probe.depth_camera.capture(warmup_frames=warmup)
            state=probe.telemetry()
            if probe.timing.snapshot()!=before:
                raise RuntimeError('sensor render advanced physical time')
            depth=frames[sc['kind']].cpu().numpy()
            stamp=FrameStamp(mapper.episode_id,'drone_0',sequence,probe.timing.physics_time_s)
            prior=mapper.snapshot() if record_depth else None
            fusion=mapper.fuse(depth,state['position_m'],state['orientation_wxyz'],cfg['camera'],stamp,kind=sc['kind'],stride=sc['pixel_stride'])
            report['frames'].append(dict(stamp=asdict(stamp),fusion=asdict(fusion),position_m=state['position_m'],orientation_wxyz=state['orientation_wxyz']))
            if record_depth:
                snap=mapper.snapshot()
                relative=f'depth_frames/frame_{sequence:05d}.npz'
                params=camera_params.get_data()
                numeric_params={}
                for key,value in params.items():
                    array=np.asarray(value)
                    if array.dtype.kind in 'biufUS':
                        numeric_params['render_camera_'+key]=array
                np.savez_compressed(args.output/relative,depth=depth,state_before=prior.state,
                    sensor_seen_before=prior.sensor_seen,state_after=snap.state,sensor_seen_after=snap.sensor_seen,
                    trusted_launch=snap.trusted_launch,position=np.array(state['position_m']),
                    orientation_wxyz=np.array(state['orientation_wxyz']),origin=np.array(spec.origin),
                    resolution=spec.resolution,sequence=sequence,time_s=stamp.time_s,
                    map_revision_before=prior.revision,map_revision_after=snap.revision,**numeric_params)
                report['frames'][-1]['depth_evidence_path']=relative
            sequence+=1
            if name:
                snap=mapper.snapshot()
                np.savez_compressed(args.output/name,depth=depth,state=snap.state,sensor_seen=snap.sensor_seen,
                    trusted_launch=snap.trusted_launch,position=np.array(state['position_m']),orientation_wxyz=np.array(state['orientation_wxyz']),
                    origin=np.array(spec.origin),resolution=spec.resolution)
            return fusion
        capture('initial_map.npz',cfg['camera']['warmup_render_frames'])
        if args.case=='viewpoint_audit':
            from racer_rmappo.viewpoint_diagnostic import run_viewpoint_diagnostic
            run_viewpoint_diagnostic(probe,cfg,task,mapper,capture,report,limits,args.output)
            code=0 if report['passed'] else 2
            return code
        if args.case in ('candidate_sequence','candidate_action_replay'):
            if args.case=='candidate_sequence':
                from racer_rmappo.candidate_sequence_diagnostic import run_candidate_sequence
                run_candidate_sequence(probe,cfg,task,mapper,capture,report,limits,args.output)
            else:
                from racer_rmappo.candidate_action_replay import run_candidate_action_replay
                run_candidate_action_replay(probe,cfg,task,mapper,capture,report,limits,args.output)
            final=mapper.snapshot()
            np.savez_compressed(args.output/'final_map.npz',state=final.state,sensor_seen=final.sensor_seen,
                trusted_launch=final.trusted_launch,origin=spec.origin,resolution=spec.resolution)
            code=0 if report['passed'] else 2
            return code
        if args.case=='candidate_collector':
            from racer_rmappo.candidate_collector import run_candidate_collector
            if args.collector_socket is None or args.worker_id is None:
                raise ValueError('collector socket and worker ID required')
            run_candidate_collector(probe,cfg,task,mapper,capture,report,limits,args.output,
                socket_path=args.collector_socket,worker_id=args.worker_id)
            final=mapper.snapshot()
            np.savez_compressed(args.output/'final_map.npz',state=final.state,sensor_seen=final.sensor_seen,
                trusted_launch=final.trusted_launch,origin=spec.origin,resolution=spec.resolution)
            code=0 if report['passed'] else 2
            return code
        if args.case in ('candidate_ppo','candidate_compare'):
            if args.case=='candidate_ppo':
                from racer_rmappo.candidate_ppo import run_candidate_ppo
                run_candidate_ppo(probe,cfg,task,mapper,capture,report,limits,args.output)
            else:
                from racer_rmappo.region_benchmark import run_region_benchmark
                run_region_benchmark(probe,cfg,task,mapper,capture,report,limits,args.output,
                    policy_name=args.comparison_policy,checkpoint_path=args.checkpoint)
            final=mapper.snapshot()
            np.savez_compressed(args.output/'final_map.npz',state=final.state,sensor_seen=final.sensor_seen,
                trusted_launch=final.trusted_launch,origin=spec.origin,resolution=spec.resolution)
            code=0 if report['passed'] else 2
            return code
        if args.case in ('continuous','map_invalidation'):
            from racer_rmappo.exploration_mission import run_continuous_mission
            hook=None
            if args.case=='map_invalidation':
                from racer_rmappo.planning_faults import DiagnosticMapOverlay,MovingMapFault,audit_map_fault_brake
                fault_cfg=task['diagnostic_map_fault']
                mapper=DiagnosticMapOverlay(mapper,fault_cfg['cell_position_m'])
                hook=MovingMapFault(mapper,probe.timing.physics_time_s+fault_cfg['trigger_after_s'])
            run_continuous_mission(probe,cfg,task,mapper,capture,report,limits,diagnostic_hook=hook)
            if hook is not None:
                audit_map_fault_brake(report,mapper,limits,1./probe.control_hz)
            final=mapper.snapshot()
            np.savez_compressed(args.output/'final_map.npz',state=final.state,sensor_seen=final.sensor_seen,
                trusted_launch=final.trusted_launch,origin=spec.origin,resolution=spec.resolution)
            code=0 if report['passed'] else 2
            return code
        snap=mapper.snapshot()
        margin=pc['tracking_margin_m']
        clearance=limits.obstacle_center_distance+margin
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m'])
        started=time.perf_counter()
        batch=generate_candidates(snap,telemetry['position_m'],slots=pc['slots'],clearance_m=clearance,bounds=bounds,
            local_route_m=pc['local_route_m'],standoff_m=pc['frontier_standoff_m'],camera=cfg['camera'])
        report['candidate_build_wall_s']=time.perf_counter()-started
        report['candidate_batch']=asdict(batch)
        feasible=[]
        for i,pose in enumerate(batch.slots):
            if pose is None or math.dist(pose.position_m,telemetry['position_m'])<.5:
                continue
            route=astar(snap,telemetry['position_m'],pose.position_m,clearance,bounds)
            turn=abs(math.atan2(math.sin(pose.yaw_rad-telemetry['yaw_rad']),math.cos(pose.yaw_rad-telemetry['yaw_rad'])))
            if route.status=='OK' and route.length_m<3.0 and (args.case=='direct' or .7<=turn<=1.7):
                feasible.append((route.length_m+.4*turn,pose.candidate_id,i,route))
        trajectory=None
        for _,_,index,route in sorted(feasible)[:12]:
            pose=batch.resolve(index,batch.batch_id)
            wall=time.perf_counter()
            trajectory,certificate=plan_bspline(snap,route,limits,start_yaw=telemetry['yaw_rad'],goal_yaw=pose.yaw_rad,
                start_time=probe.timing.physics_time_s,velocity=telemetry['linear_velocity_mps'],tracking_margin=margin)
            report['plans'].append(dict(kind='GOAL',certificate=certificate,wall_time_s=time.perf_counter()-wall,
                                       trajectory=trajectory.to_dict() if trajectory else None))
            if trajectory is not None:
                break
        if trajectory is None:
            raise RuntimeError('no certifiable observation trajectory under new vehicle clearance')
        report.update(goal_request=dict(pose=asdict(pose),candidate_batch_id=batch.batch_id),route=asdict(route),selected_action=index)
        print(f'NATIVE_PLAN target={pose.position_m} yaw={pose.yaw_rad:.3f} duration={trajectory.duration:.3f} clearance={clearance:.3f}',flush=True)
        sensor_steps=round(probe.control_hz/sc['fusion_hz'])
        decision_steps=round(probe.control_hz/pc['decision_hz'])
        if sensor_steps<1 or decision_steps<1 or any(not math.isclose(hz*n,probe.control_hz) for hz,n in ((sc['fusion_hz'],sensor_steps),(pc['decision_hz'],decision_steps))):
            raise ValueError('noninteger sampling ratios')
        mode='EXECUTING';wait_requested=False;resumed=False;observed=False
        episode_start=probe.timing.physics_time_s
        for step in range(1,round(task['execution']['max_duration_s']*probe.control_hz)+1):
            now=probe.timing.physics_time_s
            if args.case=='wait_resume' and not wait_requested and now-episode_start>=task['execution']['wait_trigger_s']:
                current=mapper.snapshot()
                yaw_rate=telemetry.get('substeps',[dict(yaw_rate_rps=0.)])[-1]['yaw_rate_rps']
                brake,cert=plan_braking_trajectory(current,telemetry['position_m'],telemetry['linear_velocity_mps'],
                    telemetry['yaw_rad'],yaw_rate,now,limits,tracking_margin=margin,trajectory_id='brake_0')
                report['plans'].append(dict(kind='WAIT_BRAKE',certificate=cert,trajectory=brake.to_dict() if brake else None))
                if brake is None:
                    raise RuntimeError('WAIT has no certified stop: '+cert['reason'])
                trajectory=brake;mode='BRAKING';wait_requested=True
                report['events'].append(dict(event='WAIT_REQUEST',time_s=now,speed_mps=telemetry['speed_mps']))
            if mode=='BRAKING' and now>=trajectory.end_time:
                mode='HOLDING';hold_start=now
                report['events'].append(dict(event='HOLD_START',time_s=now,speed_mps=telemetry['speed_mps']))
            if mode=='HOLDING' and now-hold_start>=task['execution']['wait_hold_s']:
                current=mapper.snapshot()
                route2=astar(current,telemetry['position_m'],pose.position_m,clearance,bounds)
                resumed_plan,cert=plan_bspline(current,route2,limits,start_yaw=telemetry['yaw_rad'],goal_yaw=pose.yaw_rad,
                    start_time=now,velocity=telemetry['linear_velocity_mps'],tracking_margin=margin,trajectory_id='resume_0')
                report['plans'].append(dict(kind='RESUME',certificate=cert,route=asdict(route2),trajectory=resumed_plan.to_dict() if resumed_plan else None))
                if resumed_plan is None:
                    raise RuntimeError('resume rejected: '+cert['reason'])
                trajectory=resumed_plan;mode='EXECUTING';resumed=True
                report['events'].append(dict(event='RESUME',time_s=now,speed_mps=telemetry['speed_mps']))
            if step%decision_steps==1:
                geometry=ObservedMapGeometry(mapper.snapshot())
                if now<trajectory.end_time:
                    cert=certify_trajectory(trajectory,geometry,limits,tracking_margin=margin,from_time_s=now)
                    if not cert['passed']:
                        raise RuntimeError('new map invalidated reference: '+cert['reason'])
                elif geometry.clearance(trajectory.sample(now).position,clearance+.01)<clearance:
                    raise RuntimeError('hold location invalidated')
            telemetry=probe.step_trajectory(trajectory,limits)
            if not telemetry['finite'] or telemetry['collision'] or telemetry['out_of_bounds']:
                raise RuntimeError('physical safety event')
            error=abs(math.atan2(math.sin(pose.yaw_rad-telemetry['yaw_rad']),math.cos(pose.yaw_rad-telemetry['yaw_rad'])))
            reached=(mode=='EXECUTING' and probe.timing.physics_time_s>=trajectory.end_time and
                math.dist(telemetry['position_m'],pose.position_m)<=task['execution']['goal_position_tolerance_m'] and
                error<=task['execution']['goal_yaw_tolerance_rad'] and telemetry['speed_mps']<=task['execution']['max_arrival_speed_mps'] and
                telemetry['up_z']>=math.cos(.2))
            row=dict(telemetry,step=step,time_s=probe.timing.physics_time_s,mode=mode,pose_reached=reached,
                     trajectory_id=trajectory.trajectory_id,map_revision=mapper.revision,observation_completed=False)
            if step%sensor_steps==0:
                fusion=capture('final_map.npz' if reached else None)
                row['fusion']=asdict(fusion)
                observed=reached and fusion.accepted and fusion.valid_rays>0 and fusion.free_updates+fusion.occupied_updates>0
                row['observation_completed']=observed
            report['trace'].append(row)
            if step%40==0 or observed:
                print(f'[native] step={step} mode={mode} pos_error={math.dist(telemetry["position_m"],pose.position_m):.3f} observed={observed}',flush=True)
            if observed:
                break
        physical=[s for r in report['trace'] for s in r['substeps']]
        min_gap=math.inf
        for state in physical:
            p=np.array(state['position_m']);gap=p[2]-limits.radius
            for ob in cfg['scene']['obstacles']:
                delta=np.maximum(np.abs(p-ob['position_m'])-np.array(ob['size_m'])/2,0.)
                gap=min(gap,float(np.linalg.norm(delta))-limits.radius)
            min_gap=min(min_gap,gap)
        max_speed=max(np.linalg.norm(s['velocity_mps']) for s in physical)
        max_up=max(s['velocity_mps'][2] for s in physical)
        max_down=max(-s['velocity_mps'][2] for s in physical)
        max_acc=max(s['acceleration_mps2'] for s in physical)
        max_yaw=max(abs(s['yaw_rate_rps']) for s in physical)
        max_track=max(s['tracking_error_m'] for s in physical)
        holds=[s for r in report['trace'] if r['mode']=='HOLDING' for s in r['substeps']]
        report['metrics']=dict(min_actual_surface_gap_lower_bound_m=min_gap,max_actual_speed_mps=float(max_speed),
            max_actual_ascent_mps=max_up,max_actual_descent_mps=max_down,max_actual_acceleration_mps2=max_acc,
            max_actual_yaw_rate_rps=max_yaw,max_tracking_error_m=max_track,
            max_holding_speed_mps=float(max(np.linalg.norm(s['velocity_mps']) for s in holds)) if holds else None,
            final_position_error_m=math.dist(telemetry['position_m'],pose.position_m),final_yaw_error_rad=error,
            sim_duration_s=len(report['trace'])/probe.control_hz)
        report['physics_timing']=probe.timing.report()
        report['checks'].update(observed=observed,actual_translation=math.dist(initial_position,telemetry['position_m'])>.3,
            new_information=sum(f['fusion']['new_sensor_voxels'] for f in report['frames'][1:])>0,
            obstacle_gap=min_gap>=limits.obstacle_gap,tracking_within_margin=max_track<=margin,
            actual_speed=max_speed<=limits.speed,actual_vertical_speed=max_up<=limits.ascent and max_down<=limits.descent,
            actual_acceleration=max_acc<=limits.acceleration,actual_yaw_rate=max_yaw<=limits.yaw_rate,
            no_collision_or_oob=all(not r['collision'] and not r['out_of_bounds'] for r in report['trace']),
            timing=report['physics_timing']['valid'],
            wait_resume=(wait_requested and resumed and bool(holds) and report['metrics']['max_holding_speed_mps']<=.15) if args.case=='wait_resume' else True)
        report['new_sensor_voxels']=sum(f['fusion']['new_sensor_voxels'] for f in report['frames'])
        report['passed']=all(report['checks'].values());code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        try:
            sources=[Path(__file__),args.config,args.task_config,args.vehicle_config,
                     ROOT/'training/racer_rmappo/native_trajectory.py',ROOT/'training/racer_rmappo/exploration_mapping.py',ROOT/'training/racer_rmappo/depth_returns.py',
                     ROOT/'training/racer_rmappo/exploration_planning.py',ROOT/'training/racer_rmappo/isaac_single_env.py',
                     ROOT/'training/racer_rmappo/contact_monitor.py',ROOT/'training/racer_rmappo/d455m_sensor.py',ROOT/'training/racer_rmappo/camera_projection.py',ROOT/'training/racer_rmappo/exploration_mission.py',
                     ROOT/'training/racer_rmappo/active_observation.py',ROOT/'training/racer_rmappo/viewpoint_diagnostic.py',
                     ROOT/'training/racer_rmappo/candidate_collector.py',ROOT/'training/racer_rmappo/candidate_action_replay.py',ROOT/'training/racer_rmappo/panoramic_observation.py',ROOT/'training/racer_rmappo/candidate_sequence_diagnostic.py',
                     ROOT/'training/racer_rmappo/task_potential.py',ROOT/'training/racer_rmappo/view_retry.py',ROOT/'training/racer_rmappo/execution_feedback.py',ROOT/'training/racer_rmappo/outcome_policy.py',ROOT/'training/racer_rmappo/outcome_env.py',
                     ROOT/'training/racer_rmappo/observation_memory.py',ROOT/'training/racer_rmappo/observation_attempt.py',
                     ROOT/'training/racer_rmappo/planning_faults.py',
                     *[ROOT/f'training/racer_rmappo/{name}.py' for name in ('residual_views','task_completion','task_navigation','exploration_reward','scan_curriculum','candidate_policy','candidate_env','candidate_ppo','region_tasks','region_policy','region_env','region_benchmark')]]
            report['source_sha256']={str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
            report['checks']={k:bool(v) for k,v in report['checks'].items()}
            (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            print('NATIVE_PLANNER_RESULT='+('PASS' if report['passed'] else 'FAIL'),flush=True)
            print('NATIVE_PLANNER_REPORT='+str(args.output/'report.json'),flush=True)
        except BaseException:
            code=1;traceback.print_exc()
        try:
            if camera_params is not None and probe is not None:
                camera_params.detach([probe.depth_camera.render_product_path])
            if probe:probe.close()
        except BaseException:
            code=1;traceback.print_exc()
        probe=None;gc.collect()
        close_simulation_app_safely(app,hard_exit_after_shutdown=cfg['app'].get('hard_exit_after_shutdown',False),process_exit_code=code)
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/isaac_single.yaml')
    parser.add_argument('--task-config',type=Path,default=ROOT/'configs/exploration_v3_native.yaml')
    parser.add_argument('--vehicle-config',type=Path,default=ROOT/'configs/exploration_v3_vehicle.yaml')
    parser.add_argument('--case',choices=('direct','wait_resume','proxy_contact','continuous','map_invalidation','candidate_ppo','candidate_compare','viewpoint_audit','candidate_sequence','candidate_action_replay','candidate_collector'),default='direct')
    parser.add_argument('--comparison-policy',choices=('rule','untrained','ppo'),default='rule')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--collector-socket',type=Path)
    parser.add_argument('--worker-id',type=int)
    parser.add_argument('--record-depth',action='store_true',help='Save each fused raw depth and map states for offline diagnosis; does not change actions.')
    parser.add_argument('--headless',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    import yaml
    return run(args,*[yaml.safe_load(p.read_text()) for p in (args.config,args.task_config,args.vehicle_config)])


if __name__=='__main__':
    raise SystemExit(main())
