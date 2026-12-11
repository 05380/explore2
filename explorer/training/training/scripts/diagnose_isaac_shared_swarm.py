#!/usr/bin/env python3
"""Finite same-world two-drone control diagnostic; not exploration/training."""
from pathlib import Path
import argparse,hashlib,json,sys,traceback
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(path))


def commitment(start,end,start_time,duration,drone_id,revision):
    import numpy as np
    from racer_rmappo.native_trajectory import BSplineTrajectory,open_knots
    q=np.linspace(start,end,14);q[:3]=start;q[-3:]=end
    return BSplineTrajectory(open_knots(14,5,duration),q,np.zeros(14),start_time,
        drone_id=drone_id,trajectory_id=f'{drone_id}:{start_time:.6f}',episode_id='shared_probe_0',map_revision=revision)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--headless',action='store_true');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import yaml,numpy as np
    cfg=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=args.headless,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe=None;code=2
    report=dict(schema='shared_swarm_control_probe_v1',passed=False,checks={},phases=[],trace=[],messages=[],
        robot_count=2,physics_world_count=1,ppo_connected=False,cameras_connected=False,map_sharing=False,
        exploration_success_proven=False,decentralized_negotiation_verified=False,
        scope='fixed jointly certified trajectories in an explicitly surveyed empty launch volume; no sensor-derived map, online replanning or learning',
        vehicle=vehicle,config=cfg)
    try:
        from racer_rmappo.isaac_swarm_probe import IsaacSharedSwarmProbe
        from racer_rmappo.native_trajectory import VehicleLimits,ObservedMapGeometry,certify_trajectory
        from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap
        from racer_rmappo.peer_communication import PeerIntentInbox,PeerTrajectoryUpdate,PeerIntentUnavailable
        limits=VehicleLimits.from_config(vehicle)
        mapper=ObservedVoxelMap(MapSpec((-6.,-6.,0.),(24,24,10),.5),'shared_probe_0')
        mapper.add_surveyed_launch_box((-5.,-5.,.5),(5.,5.,4.5));snapshot=mapper.snapshot()
        report['surveyed_prior']=dict(lower_m=[-5,-5,.5],upper_m=[5,5,4.5],independent_of_training_maps=True)
        probe=IsaacSharedSwarmProbe(cfg,limits,[[-1.25,-1.,2.5],[1.25,-1.,2.5]])
        report['collision_geometry']=probe.collision_geometry
        report['ground_geometry']=probe.ground_geometry
        report['checks']['surveyed_fixture_verified']=probe.ground_geometry['verified']
        report['checks']['two_verified_collision_envelopes']=len(probe.collision_geometry)==2 and all(x['verified'] for x in probe.collision_geometry)
        report['native_articulation_shape']=list(probe.drone.shape)
        from racer_rmappo.flight_model import flight_model_contract
        report['flight_model']=flight_model_contract(cfg)
        report['dynamics_readback']=probe.drone.dynamics_readback() if hasattr(probe.drone,'dynamics_readback') else None
        boxes={name:PeerIntentInbox(episode_id=snapshot.episode_id,frame_id=snapshot.spec.frame_id,local_id=name,
            peer_radii_m={other:limits.radius for other in probe.ids if other!=name}) for name in probe.ids}
        sequence=0
        def send(plans,now):
            nonlocal sequence
            for sender,t in plans.items():
                msg=PeerTrajectoryUpdate(t,sequence,now,t.end_time+1.,limits.radius)
                # Actual encode/decode path; no shared Python trajectory object.
                decoded=PeerTrajectoryUpdate.from_payload(json.loads(json.dumps(msg.to_payload())))
                for recipient,box in boxes.items():
                    if recipient==sender:continue
                    result=box.receive(decoded,now_s=now)
                    report['messages'].append(dict(sender=sender,recipient=recipient,sequence=sequence,time_s=now,payload=msg.to_payload(),**result))
                    if not result['accepted']:raise RuntimeError('fresh commitment rejected')
            sequence+=1
        def certificates(plans,now):
            results={}
            for name,t in plans.items():
                peers=boxes[name].require_intents(now_s=now,until_s=t.end_time)
                results[name]=certify_trajectory(t,ObservedMapGeometry(snapshot),limits,tracking_margin=.15,
                    peers=peers,from_time_s=now)
            return results
        def phase(name,ends,duration,drop=False):
            now=probe.timing.physics_time_s;starts=probe.state()[:,:3].cpu().numpy()
            plans={k:commitment(starts[i],ends[i],now,duration,k,snapshot.revision) for i,k in enumerate(probe.ids)}
            send(plans,now);certs=certificates(plans,now)
            if not all(c['passed'] for c in certs.values()):raise RuntimeError('joint phase rejected: '+str(certs))
            entry=dict(name=name,start_time_s=now,duration_s=duration,trajectories={k:t.to_dict() for k,t in plans.items()},certificates=certs,missing_intent_checks=0,stale_checks=0,fresh_checks=0,
                locked_unchanged_commitments=True,network_failure_handling='decline new planning and retain pre-certified stationary commitments' if drop else 'periodic serialized heartbeat')
            report['phases'].append(entry)
            steps=int(round(duration/(probe.physics_dt*probe.substeps)))
            for n in range(steps):
                at=probe.timing.physics_time_s;elapsed=at-now
                dropping=drop and 1.<=elapsed<2.5
                if n and n%10==0 and not dropping:send(plans,at)
                for box in boxes.values():
                    try:
                        box.require_intents(now_s=at,until_s=plans[probe.ids[0]].end_time)
                        entry['fresh_checks']+=1
                    except PeerIntentUnavailable as error:
                        if not drop:raise
                        # Only this isolated stationary phase has a previously
                        # jointly certified, unchanged hold covering the outage.
                        if any(np.linalg.norm(t.derivative_bounds()['speed'])>1e-9 for t in plans.values()):raise
                        entry['missing_intent_checks']+=1
                        entry['stale_checks']+=int(all(reason=='STALE_SOURCE' for reason in error.reasons.values()))
                row=probe.step_trajectories(plans);row['phase']=name;report['trace'].append(row)
                if n%20==19:print(f'SHARED_SWARM phase={name} seconds={probe.timing.physics_time_s:.2f} gap={row["substeps"][-1]["min_peer_surface_gap_lower_bound_m"]:.3f}',flush=True)
            entry['end_positions_m']=probe.state()[:,:3].cpu().numpy().tolist()
            entry['end_error_m']=np.linalg.norm(np.array(entry['end_positions_m'])-np.array(ends),axis=1).tolist()
        phase('hover_with_missing_heartbeats',[[-1.25,-1.,2.5],[1.25,-1.,2.5]],4.,drop=True)
        # Counterfactual joint swap is checked in an isolated inbox. It is never
        # installed into the running controllers or published to the live inbox.
        now=probe.timing.physics_time_s;starts=probe.state()[:,:3].cpu().numpy()
        swap={k:commitment(starts[i],[starts[1-i,0],1.,2.5],now,12.,k,snapshot.revision) for i,k in enumerate(probe.ids)}
        from racer_rmappo.native_trajectory import PeerIntent
        rejected={k:certify_trajectory(t,ObservedMapGeometry(snapshot),limits,tracking_margin=.15,
            peers=tuple(PeerIntent(v,limits.radius,now,v.end_time) for other,v in swap.items() if other!=k)) for k,t in swap.items()}
        report['crossing_rejection']=dict(plans={k:v.to_dict() for k,v in swap.items()},certificates=rejected,executed=False)
        report['checks']['conflicting_paths_rejected_before_execution']=all(not c['passed'] and c['reason']=='PEER_SEPARATION' for c in rejected.values())
        if not report['checks']['conflicting_paths_rejected_before_execution']:raise RuntimeError('counterfactual conflict check failed')
        phase('parallel_translation',[[-1.25,1.,2.5],[1.25,1.,2.5]],12.)
        phase('settle',[[-1.25,1.,2.5],[1.25,1.,2.5]],2.)
        rows=[s for action in report['trace'] for s in action['substeps']];agents=[a for s in rows for a in s['agents']]
        timing=probe.timing.report();report['physics_timing']=timing
        report['per_drone_controller_updates']=probe.per_drone_controller_updates
        metrics=dict(min_peer_outer_gap_m=min(s['min_peer_surface_gap_lower_bound_m'] for s in rows),
            min_ground_outer_gap_m=min(a['ground_surface_gap_lower_bound_m'] for a in agents),
            max_speed_mps=max(np.linalg.norm(a['velocity_mps']) for a in agents),
            max_vertical_speed_mps=max(abs(a['velocity_mps'][2]) for a in agents),
            max_acceleration_mps2=max(a['acceleration_mps2'] for a in agents),
            max_yaw_rate_rps=max(abs(a['yaw_rate_rps']) for a in agents),
            max_tracking_error_m=max(a['tracking_error_m'] for a in agents))
        report['metrics']=metrics
        report['checks'].update(shared_clock=timing['valid'] and timing['physics_steps']==len(rows)==2160,
            all_agents_controlled_on_every_tick=all(v==len(rows) for v in probe.per_drone_controller_updates.values()),
            actual_peer_outer_gap=metrics['min_peer_outer_gap_m']>=limits.peer_gap,
            actual_obstacle_outer_gap=metrics['min_ground_outer_gap_m']>=limits.obstacle_gap,
            dynamic_limits=metrics['max_speed_mps']<=limits.speed and metrics['max_vertical_speed_mps']<=min(limits.ascent,limits.descent)
                and metrics['max_acceleration_mps2']<=limits.acceleration and metrics['max_yaw_rate_rps']<=limits.yaw_rate,
            tracking_margin=metrics['max_tracking_error_m']<=.15,
            no_collision_or_oob=all(a['finite'] and not a['collision'] and not a['out_of_bounds'] for a in agents),
            missing_heartbeats_block_new_planning=report['phases'][0]['stale_checks']>0,
            heartbeat_recovery=all(e['fresh_checks']>0 for e in report['phases']),
            both_complete_motion=max(report['phases'][1]['end_error_m'])<.15 and max(report['phases'][2]['end_error_m'])<.05)
        report['passed']=bool(all(report['checks'].values()));code=0 if report['passed'] else 2
        print('SHARED_SWARM_RESULT='+json.dumps(dict(passed=report['passed'],checks=report['checks'],metrics=metrics)),flush=True)
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        if probe is not None:
            try:probe.close()
            except BaseException:report['close_exception']=traceback.format_exc();report['passed']=False;code=2
        files=['training/racer_rmappo/isaac_swarm_probe.py','training/racer_rmappo/peer_communication.py',
            'training/racer_rmappo/native_trajectory.py','training/racer_rmappo/physics_timing.py',
            'training/racer_rmappo/contact_monitor.py','training/racer_rmappo/isaac_single_env.py',
            'training/racer_rmappo/exploration_mapping.py','training/scripts/diagnose_isaac_shared_swarm.py']
        report['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)
    return code

if __name__=='__main__':raise SystemExit(main())
