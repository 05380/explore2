#!/usr/bin/env python3
"""Recompute same-world control evidence; does not claim exploration success."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from racer_rmappo.native_trajectory import VehicleLimits,ObservedMapGeometry,certify_trajectory,PeerIntent
from racer_rmappo.peer_communication import PeerTrajectoryUpdate,PeerIntentInbox,PeerIntentUnavailable
from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap


def unpack(d,radius):
    return PeerTrajectoryUpdate.from_payload(dict(schema='peer_trajectory_update_v1',sequence=0,
        sent_time_s=d['start_time_s'],valid_until_s=d['start_time_s']+d['duration_s'],radius_m=radius,trajectory=d)).trajectory


def audit(directory):
    report=json.loads((directory/'report.json').read_text());l=VehicleLimits.from_config(report['vehicle']);checks={}
    checks['native_success']=report['passed'] and all(report['checks'].values())
    checks['scope_explicit']=report['physics_world_count']==1 and report['robot_count']==2 and report['native_articulation_shape']==[1,2] and not report['ppo_connected'] and not report['cameras_connected']
    frozen=directory.parent/'frozen/training'
    manifest=json.loads((directory.parent/'source_manifest.json').read_text())
    checks['frozen_sources_exact']=all(hashlib.sha256((frozen/f).read_bytes()).hexdigest()==h for f,h in manifest.items())
    checks['executed_sources_match_manifest']=all(manifest.get(f)==h for f,h in report['source_sha256'].items())
    ground=report['ground_geometry'];checks['native_ground_geometry']=ground['verified'] and np.allclose(ground['size_m'],[30,30,.1]) and np.allclose(ground['center_m'],[0,0,-.05]) and abs(ground['top_z_m'])<1e-6
    checks['collider_dimensions']=len(report['collision_geometry'])==2 and all(c['verified'] and len(c['enabled_colliders'])==1 and np.allclose(c['size_m'],l.dimensions_m) for c in report['collision_geometry'])
    mapper=ObservedVoxelMap(MapSpec((-6.,-6.,0.),(24,24,10),.5),'shared_probe_0')
    mapper.add_surveyed_launch_box(report['surveyed_prior']['lower_m'],report['surveyed_prior']['upper_m']);snapshot=mapper.snapshot()
    ids=('drone_0','drone_1');all_refs={}
    for phase in report['phases']:
        plans={k:unpack(v,l.radius) for k,v in phase['trajectories'].items()};all_refs[phase['name']]=plans
        checks[phase['name']+'_joint_certificate']=set(plans)==set(ids) and all(certify_trajectory(t,ObservedMapGeometry(snapshot),l,tracking_margin=.15,
            peers=[PeerIntent(other,l.radius,phase['start_time_s'],other.end_time+1.) for k,other in plans.items() if k!=name])['passed'] for name,t in plans.items())
    conflict={k:unpack(v,l.radius) for k,v in report['crossing_rejection']['plans'].items()}
    checks['crossing_rejected']=not report['crossing_rejection']['executed'] and all(certify_trajectory(t,ObservedMapGeometry(snapshot),l,tracking_margin=.15,
        peers=[PeerIntent(v,l.radius,t.start_time,v.end_time) for k,v in conflict.items() if k!=name])['reason']=='PEER_SEPARATION' for name,t in conflict.items())
    rows=[s for r in report['trace'] for s in r['substeps']];dt=report['config']['sim']['physics_dt']
    times=np.array([s['time_s'] for s in rows]);positions=np.array([[a['position_m'] for a in s['agents']] for s in rows])
    velocity=np.array([[a['velocity_mps'] for a in s['agents']] for s in rows])
    orientation=np.array([[a['orientation_wxyz'] for a in s['agents']] for s in rows])
    checks['clock_is_one_world']=len(rows)==2160 and np.allclose(np.diff(np.r_[0,times]),dt,rtol=1e-5,atol=1e-8)
    timing=report['physics_timing'];checks['all_controllers_every_tick']=timing['physics_steps']==timing['controller_updates']==timing['force_applications']==len(rows) and all(report['per_drone_controller_updates'][k]==len(rows) for k in ids)
    checks['agent_order_on_every_tick']=all(tuple(a['drone_id'] for a in s['agents'])==ids for s in rows)
    gaps=np.linalg.norm(positions[:,0]-positions[:,1],axis=1)-2*l.radius
    refs=np.array([[all_refs[action['phase']][k].sample(s['time_s']).position for k in ids] for action in report['trace'] for s in action['substeps']])
    errors=np.linalg.norm(positions-refs,axis=-1)
    accel=np.linalg.norm(np.diff(velocity,axis=0,prepend=np.zeros((1,2,3)))/dt,axis=-1)
    w,x,y,z=np.moveaxis(orientation,-1,0);yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));dy=np.diff(yaw,axis=0,prepend=np.zeros((1,2)));yaw_rate=np.arctan2(np.sin(dy),np.cos(dy))/dt
    checks['finite_physical_samples']=all(np.isfinite(v).all() for v in (positions,velocity,orientation,refs))
    checks['measured_peer_outer_gap']=gaps.min()>=l.peer_gap
    checks['measured_ground_outer_gap']=(positions[:,:,2]-l.radius-ground['top_z_m']).min()>=l.obstacle_gap
    checks['measured_tracking']=errors.max()<=.15
    checks['measured_dynamics']=np.linalg.norm(velocity,axis=-1).max()<=l.speed and velocity[:,:,2].max()<=l.ascent and -velocity[:,:,2].min()<=l.descent and accel.max()<=l.acceleration and abs(yaw_rate).max()<=l.yaw_rate
    checks['recorded_measurements_match']=np.allclose(gaps,[s['min_peer_surface_gap_lower_bound_m'] for s in rows],atol=1e-7) and np.allclose(errors,[[a['tracking_error_m'] for a in s['agents']] for s in rows],atol=1e-7) and np.allclose(accel,[[a['acceleration_mps2'] for a in s['agents']] for s in rows],atol=1e-6)
    motion=[a for a in report['trace'] if a['phase']=='parallel_translation']
    final=np.array([a['position_m'] for a in motion[-1]['substeps'][-1]['agents']])
    begins=np.stack([all_refs['parallel_translation'][k].sample(all_refs['parallel_translation'][k].start_time).position for k in ids])
    goals=np.stack([all_refs['parallel_translation'][k].sample(all_refs['parallel_translation'][k].end_time).position for k in ids])
    checks['both_actual_two_meter_translations']=bool(np.all(np.linalg.norm(final-begins,axis=-1)>1.9) and np.max(np.linalg.norm(final-goals,axis=-1))<.15 and np.max(np.linalg.norm(positions[-1]-goals,axis=-1))<.05)
    checks['contacts_clear']=all(not a['collision'] and not a['contact_geometry_bodies'] and a['max_contact_force_n']<=report['config']['collision']['contact_force_threshold_n'] for s in rows for a in s['agents'])
    lower=np.array(report['config']['scene']['flight_bounds_min_m']);upper=np.array(report['config']['scene']['flight_bounds_max_m'])
    checks['actual_bounds']=bool((positions>=lower).all() and (positions<=upper).all())
    # Replay the actual serialized traffic against the action-start world times.
    boxes={name:PeerIntentInbox(episode_id=snapshot.episode_id,frame_id=snapshot.spec.frame_id,local_id=name,peer_radii_m={k:l.radius for k in ids if k!=name}) for name in ids}
    messages=iter(report['messages']);message=next(messages,None);now=0.;stale=0;recovered=False;wire_ok=True
    for action in report['trace']:
        while message is not None and message['time_s']<=now+1e-6:
            update=PeerTrajectoryUpdate.from_payload(message['payload'])
            wire_ok &= update.trajectory.drone_id==message['sender'] and update.sequence==message['sequence'] and abs(update.sent_time_s-message['time_s'])<1e-8
            result=boxes[message['recipient']].receive(update,now_s=message['time_s'])
            wire_ok &= result['accepted']==message['accepted'] and result['reason']==message['reason']
            message=next(messages,None)
        for box in boxes.values():
            try:
                box.require_intents(now_s=now,until_s=all_refs[action['phase']][ids[0]].end_time)
                if stale:recovered=True
            except PeerIntentUnavailable as error:
                if action['phase']!='hover_with_missing_heartbeats' or any(v!='STALE_SOURCE' for v in error.reasons.values()):raise
                stale+=1
        now=action['substeps'][-1]['time_s']
    checks['serialized_traffic_replay']=wire_ok and message is None
    checks['stationary_missing_intents_rejected_then_recovered']=stale>0 and recovered and stale==report['phases'][0]['stale_checks']
    metrics=dict(min_peer_outer_gap_m=float(gaps.min()),max_tracking_error_m=float(errors.max()),max_speed_mps=float(np.linalg.norm(velocity,axis=-1).max()),max_acceleration_mps2=float(accel.max()),physics_steps=len(rows),simulated_seconds=float(times[-1]),stale_planning_rejections=stale)
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,metrics=metrics,auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='fixed two-drone control in surveyed free volume; no depth mapping, exploration, decentralized negotiation or moving communication failure recovery',
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest())
    (directory/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    result=audit(a.directory);print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 2)
