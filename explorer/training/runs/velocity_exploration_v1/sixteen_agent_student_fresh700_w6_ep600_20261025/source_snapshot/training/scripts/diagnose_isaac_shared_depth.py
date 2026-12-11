#!/usr/bin/env python3
"""Same-world dual-camera measurement and independent-map diagnostic."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,sys,traceback
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(p))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--headless',action='store_true');p.add_argument('--exchange-maps',action='store_true');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import yaml,numpy as np
    cfg=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text());vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=args.headless,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe=None;exchange=None;code=2;local_reports={};mappers={}
    report=dict(schema='shared_dual_depth_v1',passed=False,checks={},trace=[],capture_pairs=[],robot_count=2,world_count=1,
        camera_range_m=[cfg['camera']['min_depth_m'],cfg['camera']['max_depth_m']],ppo_connected=False,map_sharing=args.exchange_maps,
        exploration_success_proven=False,scope='short fixed motion in surveyed launch space; independent actual-depth maps; no shared-map reward or learned action',config=cfg,vehicle=vehicle)
    task=dict(map=dict(origin=[-5.,-5.,0.],shape=[24,20,10],resolution=.5,frame_id='world',
        surveyed_launch_min_m=[-2.5,-3.5,.5],surveyed_launch_max_m=[2.5,3.5,4.5]),sensor=dict(kind='distance_to_image_plane',pixel_stride=8))
    fixtures=[dict(name='near_board',position_m=[4.,-1.25,2.5],size_m=[.2,2.,4.]),dict(name='far_board',position_m=[4.8,1.25,2.5],size_m=[.2,2.,4.])]
    try:
        from racer_rmappo.isaac_swarm_probe import IsaacSharedSwarmProbe
        from racer_rmappo.native_trajectory import VehicleLimits,ObservedMapGeometry,certify_trajectory,PeerIntent
        from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
        from diagnose_isaac_shared_swarm import commitment
        limits=VehicleLimits.from_config(vehicle);mc=task['map'];sc=task['sensor']
        spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        for o in fixtures:
            if np.all(np.array(mc['surveyed_launch_max_m'])>np.array(o['position_m'])-np.array(o['size_m'])/2) and np.all(np.array(mc['surveyed_launch_min_m'])<np.array(o['position_m'])+np.array(o['size_m'])/2):
                raise RuntimeError('surveyed prior intersects a diagnostic fixture')
        starts=[[0.,-1.25,2.5],[0.,1.25,2.5]];ends=[[.75,-1.25,2.5],[.75,1.25,2.5]]
        probe=IsaacSharedSwarmProbe(cfg,limits,starts,enable_depth=True,obstacles=fixtures)
        report.update(collision_geometry=probe.collision_geometry,ground_geometry=probe.ground_geometry,fixture_geometry=probe.fixture_geometry,
            native_articulation_shape=list(probe.drone.shape),task_config=task)
        for name in probe.ids:
            mapper=ObservedVoxelMap(spec,'shared_probe_0');mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m']);mappers[name]=mapper
            path=args.output/name;(path/'depth_frames').mkdir(parents=True)
            local_reports[name]=dict(schema='shared_camera_local_map_v1',drone_id=name,config=cfg,task_config=task,frames=[],map_source_ids=[name],map_sharing=False)
        if args.exchange_maps:
            from racer_rmappo.map_exchange_diagnostic import MapExchangeDiagnostic
            exchange=MapExchangeDiagnostic(mappers,args.output)
        snapshot=mappers[probe.ids[0]].snapshot()
        plans={name:commitment(starts[i],ends[i],probe.timing.physics_time_s,8.,name,snapshot.revision) for i,name in enumerate(probe.ids)}
        certs={name:certify_trajectory(t,ObservedMapGeometry(snapshot),limits,tracking_margin=.15,
            peers=[PeerIntent(other,limits.radius,0.,other.end_time) for k,other in plans.items() if k!=name]) for name,t in plans.items()}
        report['plans']={k:v.to_dict() for k,v in plans.items()};report['certificates']=certs
        if not all(c['passed'] for c in certs.values()):raise RuntimeError('fixed dual-camera motion rejected: '+str(certs))
        sequence=0
        def capture():
            nonlocal sequence
            before_clock=probe.timing.snapshot();before_pose=probe.state().cpu().numpy().copy()
            data=probe.depth.capture(cfg['camera']['warmup_render_frames'] if sequence==0 else 1)
            state=probe.state().cpu().numpy();after_clock=probe.timing.snapshot()
            if before_clock!=after_clock or not np.array_equal(before_pose,state):raise RuntimeError('sensor capture changed physics state')
            pair=dict(sequence=sequence,time_s=data['physics_time_s'],physics_steps_before=before_clock[0],physics_steps_after=after_clock[0],render_frames=data['render_frames'],sources={})
            for i,name in enumerate(probe.ids):
                source=data['sources'][name];depth=source['depth'][sc['kind']].numpy();stamp=FrameStamp('shared_probe_0',name,sequence,data['physics_time_s'])
                mapper=mappers[name];before=mapper.snapshot();fusion=mapper.fuse(depth,state[i,:3],state[i,3:7],cfg['camera'],stamp,kind=sc['kind'],stride=sc['pixel_stride']);after=mapper.snapshot()
                relative=f'depth_frames/frame_{sequence:05d}.npz';params={'render_camera_'+k:v for k,v in source['render_params'].items()}
                np.savez_compressed(args.output/name/relative,depth=depth,state_before=before.state,state_after=after.state,
                    sensor_seen_before=before.sensor_seen,sensor_seen_after=after.sensor_seen,trusted_launch=after.trusted_launch,
                    position=state[i,:3],orientation_wxyz=state[i,3:7],origin=np.array(spec.origin),resolution=spec.resolution,sequence=sequence,time_s=stamp.time_s,
                    map_revision_before=before.revision,map_revision_after=after.revision,**params)
                row=dict(stamp=asdict(stamp),fusion=asdict(fusion),position_m=state[i,:3].tolist(),orientation_wxyz=state[i,3:7].tolist(),
                    depth_evidence_path=relative,camera_prim_path=source['camera_prim_path'],render_product_path=source['render_product_path'])
                local_reports[name]['frames'].append(row);pair['sources'][name]=dict(camera_prim_path=source['camera_prim_path'],render_product_path=source['render_product_path'],new_sensor_voxels=fusion.new_sensor_voxels,valid_rays=fusion.valid_rays)
                if sequence==0:
                    odds=mapper.log_odds.copy();duplicate=mapper.fuse(depth,state[i,:3],state[i,3:7],cfg['camera'],stamp,kind=sc['kind'],stride=sc['pixel_stride'])
                    report['checks'][name+'_duplicate_frame_rejected']=not duplicate.accepted and np.array_equal(odds,mapper.log_odds) and mapper.revision==after.revision
            if exchange is not None:exchange.capture(sequence,data['physics_time_s'])
            report['capture_pairs'].append(pair);sequence+=1
        for n in range(160):
            report['trace'].append(probe.step_trajectories(plans))
            if n%4==0:capture()
            if n%20==19:print(f'SHARED_DEPTH seconds={probe.timing.physics_time_s:.2f} pairs={sequence}',flush=True)
        capture()
        report['physics_timing']=probe.timing.report();report['per_drone_controller_updates']=probe.per_drone_controller_updates
        rows=[s for a in report['trace'] for s in a['substeps']];agents=[a for s in rows for a in s['agents']]
        report['metrics']=dict(min_peer_outer_gap_m=min(s['min_peer_surface_gap_lower_bound_m'] for s in rows),
            min_obstacle_outer_gap_m=min(a['obstacle_surface_gap_lower_bound_m'] for a in agents),
            max_speed_mps=max(float(np.linalg.norm(a['velocity_mps'])) for a in agents),max_acceleration_mps2=max(a['acceleration_mps2'] for a in agents),
            max_tracking_error_m=max(a['tracking_error_m'] for a in agents),final_goal_error_m=np.linalg.norm(probe.state()[:,:3].cpu().numpy()-np.array(ends),axis=1).tolist())
        report['checks'].update(native_geometries=all(c['verified'] for c in probe.collision_geometry+probe.fixture_geometry) and probe.ground_geometry['verified'],
            joint_certificate=all(c['passed'] for c in certs.values()),one_world_clock=report['physics_timing']['valid'] and report['physics_timing']['physics_steps']==960,
            no_render_physics=report['physics_timing']['render_physics_steps']==0,complete_capture_pairs=len(report['capture_pairs'])==41,
            camera_products_distinct=all(len({v['render_product_path'] for v in p['sources'].values()})==2 for p in report['capture_pairs']),
            same_physical_capture_time=all(p['physics_steps_before']==p['physics_steps_after'] for p in report['capture_pairs']),
            both_measured_information=all(sum(f['fusion']['new_sensor_voxels'] for f in r['frames'])>0 for r in local_reports.values()),
            both_complete_motion=max(report['metrics']['final_goal_error_m'])<.05,
            safe_motion=all(a['finite'] and not a['collision'] and not a['out_of_bounds'] for a in agents)
                and report['metrics']['min_peer_outer_gap_m']>=limits.peer_gap and report['metrics']['min_obstacle_outer_gap_m']>=limits.obstacle_gap
                and report['metrics']['max_speed_mps']<=limits.speed and report['metrics']['max_acceleration_mps2']<=limits.acceleration)
        if exchange is not None:
            result=exchange.finish();report['map_exchange_metrics']=result['metrics'];report['checks']['map_exchange']=result['passed']
        report['passed']=bool(all(report['checks'].values()));code=0 if report['passed'] else 2
        print('SHARED_DEPTH_RESULT='+json.dumps(dict(passed=report['passed'],checks=report['checks'],metrics=report['metrics'])),flush=True)
    except BaseException:report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        if probe is not None:
            report['physics_timing']=probe.timing.report()
            for name,r in local_reports.items():
                r['physics_timing']=report['physics_timing'];r['passed']=report['passed']
                (args.output/name/'report.json').write_text(json.dumps(r,indent=2)+'\n')
                snap=mappers[name].snapshot();np.savez_compressed(args.output/name/'final_map.npz',state=snap.state,sensor_seen=snap.sensor_seen,trusted_launch=snap.trusted_launch,log_odds=mappers[name].log_odds)
            try:probe.close()
            except BaseException:report['close_exception']=traceback.format_exc();report['passed']=False;code=2
        files=['training/racer_rmappo/isaac_swarm_probe.py','training/racer_rmappo/shared_depth.py','training/racer_rmappo/d455m_sensor.py','training/racer_rmappo/camera_projection.py',
            'training/racer_rmappo/exploration_mapping.py','training/racer_rmappo/map_exchange.py','training/racer_rmappo/map_exchange_diagnostic.py','training/racer_rmappo/native_trajectory.py','training/racer_rmappo/isaac_single_env.py','training/racer_rmappo/contact_monitor.py',
            'training/racer_rmappo/physics_timing.py','training/scripts/diagnose_isaac_shared_depth.py','training/scripts/diagnose_isaac_shared_swarm.py']
        report['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)
    return code

if __name__=='__main__':raise SystemExit(main())
