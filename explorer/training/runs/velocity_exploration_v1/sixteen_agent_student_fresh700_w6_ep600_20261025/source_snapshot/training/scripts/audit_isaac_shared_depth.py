#!/usr/bin/env python3
"""Audit raw per-camera evidence against each body and independent USD fixtures."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import rotation_wxyz,MapSpec,ObservedVoxelMap
from racer_rmappo.native_trajectory import VehicleLimits,PeerIntent,ObservedMapGeometry,certify_trajectory
from racer_rmappo.peer_communication import PeerTrajectoryUpdate
from audit_isaac_depth_evidence import audit as audit_depth


def audit(directory):
    report=json.loads((directory/'report.json').read_text());checks={};details={};c=report['config']['camera'];limits=VehicleLimits.from_config(report['vehicle'])
    checks['native_passed']=report['passed'] and all(report['checks'].values())
    checks['scope']=report['robot_count']==2 and report['world_count']==1 and not report['ppo_connected'] and isinstance(report['map_sharing'],bool)
    frozen=directory.parent/'frozen/training';manifest=json.loads((directory.parent/'source_manifest.json').read_text())
    checks['executed_sources_exact']=all(hashlib.sha256((frozen/f).read_bytes()).hexdigest()==h==manifest[f] for f,h in report['source_sha256'].items())
    checks['camera_contract']=c['min_depth_m']==.2 and c['max_depth_m']==5. and c['projection_convention']=='pixel_centers_v2'
    rows=[s for a in report['trace'] for s in a['substeps']];times=np.array([s['time_s'] for s in rows]);dt=report['config']['sim']['physics_dt']
    pos=np.array([[a['position_m'] for a in s['agents']] for s in rows]);vel=np.array([[a['velocity_mps'] for a in s['agents']] for s in rows]);quat=np.array([[a['orientation_wxyz'] for a in s['agents']] for s in rows])
    checks['one_shared_clock']=len(rows)==960 and np.allclose(np.diff(np.r_[0.,times]),dt,atol=1e-8,rtol=1e-5)
    timing=report['physics_timing'];checks['one_batch_per_physical_step']=timing['controller_updates']==timing['force_applications']==timing['physics_steps']==960 and all(report['per_drone_controller_updates'][k]==960 for k in ('drone_0','drone_1'))
    checks['render_does_not_step']=timing['render_physics_steps']==0 and all(x['physics_steps_before']==x['physics_steps_after'] for x in report['capture_pairs'])
    checks['capture_budget']=len(report['capture_pairs'])==41
    peer_gap=np.linalg.norm(pos[:,0]-pos[:,1],axis=1)-2*limits.radius
    checks['actual_peer_gap']=peer_gap.min()>=limits.peer_gap
    accel=np.linalg.norm(np.diff(vel,axis=0,prepend=np.zeros((1,2,3)))/dt,axis=-1)
    w,x,y,z=np.moveaxis(quat,-1,0);yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));dy=np.diff(yaw,axis=0,prepend=np.zeros((1,2)));rate=np.arctan2(np.sin(dy),np.cos(dy))/dt
    checks['actual_dynamics']=np.linalg.norm(vel,axis=-1).max()<=limits.speed and vel[:,:,2].max()<=limits.ascent and -vel[:,:,2].min()<=limits.descent and accel.max()<=limits.acceleration and abs(rate).max()<=limits.yaw_rate
    physical_gap=pos[:,:,2]-limits.radius-report['ground_geometry']['top_z_m']
    for f in report['fixture_geometry']:
        distance=np.linalg.norm(np.maximum(np.abs(pos-np.array(f['position_m']))-np.array(f['size_m'])/2,0),axis=-1)-limits.radius
        physical_gap=np.minimum(physical_gap,distance)
    checks['actual_obstacle_gap']=physical_gap.min()>=limits.obstacle_gap
    checks['collision_geometry']=all(q['verified'] and np.allclose(q['size_m'],limits.dimensions_m) for q in report['collision_geometry']) and report['ground_geometry']['verified'] and all(q['verified'] for q in report['fixture_geometry'])
    checks['no_contacts_or_bounds']=all(a['finite'] and not a['collision'] and not a['out_of_bounds'] for s in rows for a in s['agents'])
    mc=report['task_config']['map'];mapper=ObservedVoxelMap(MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id']),'shared_probe_0');mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m'])
    snapshot=mapper.snapshot();plans={}
    for name,d in report['plans'].items():
        plans[name]=PeerTrajectoryUpdate.from_payload(dict(schema='peer_trajectory_update_v1',sequence=0,sent_time_s=d['start_time_s'],valid_until_s=d['start_time_s']+d['duration_s'],radius_m=limits.radius,trajectory=d)).trajectory
    checks['joint_certificate_replay']=all(certify_trajectory(t,ObservedMapGeometry(snapshot),limits,tracking_margin=.15,
        peers=[PeerIntent(other,limits.radius,0.,other.end_time) for name2,other in plans.items() if name2!=name])['passed'] for name,t in plans.items())
    refs=np.array([[plans[name].sample(at).position for name in ('drone_0','drone_1')] for at in times])
    checks['actual_tracking']=np.linalg.norm(refs-pos,axis=-1).max()<=.15
    checks['actual_motion']=np.linalg.norm(pos[-1]-pos[0],axis=-1).min()>.7 and np.linalg.norm(pos[-1]-refs[-1],axis=-1).max()<.05
    finals={};center_data={};frame_ids={}
    for index,name in enumerate(('drone_0','drone_1')):
        local=directory/name;r=json.loads((local/'report.json').read_text());checks[name+'_fresh_full_depth_audit']=audit_depth(local)==0
        checks[name+'_same_sensor_config']=r['config']==report['config'] and r['task_config']==report['task_config']
        checks[name+'_only_own_source']=r['drone_id']==name and r['map_source_ids']==[name] and not r['map_sharing'] and all(f['stamp']['drone_id']==name and f['stamp']['episode_id']=='shared_probe_0' for f in r['frames'])
        camera_path=report['collision_geometry'][index]['enabled_colliders'][0].split('/base_link/')[0]+'/base_link/'+c['prim_name']
        checks[name+'_camera_parent']=all(f['camera_prim_path']==camera_path for f in r['frames'])
        stamps=[f['stamp']['sequence'] for f in r['frames']];checks[name+'_sequence_complete']=stamps==list(range(41))
        matched=True;camera_matched=True;expected=[];actual=[];raw_hashes=[];frame_ids[name]=[]
        for frame,pair in zip(r['frames'],report['capture_pairs']):
            with np.load(local/frame['depth_evidence_path']) as data:
                at=frame['stamp']['time_s'];j=int(np.argmin(abs(times-at)));expected_body=rows[j]['agents'][index]
                matched &= abs(times[j]-at)<1e-8 and abs(pair['time_s']-at)<1e-8 and pair['sequence']==frame['stamp']['sequence']
                matched &= np.allclose(data['position'],expected_body['position_m'],atol=1e-8) and np.allclose(data['orientation_wxyz'],expected_body['orientation_wxyz'],atol=1e-8)
                matched &= abs(float(data['time_s'])-at)<1e-8 and int(data['sequence'])==frame['stamp']['sequence']
                camera_matched &= frame['camera_prim_path']==pair['sources'][name]['camera_prim_path'] and frame['render_product_path']==pair['sources'][name]['render_product_path']
                frame_ids[name].append((at,frame['render_product_path']))
                rotation=rotation_wxyz(data['orientation_wxyz']);camera_pos=data['position']+rotation@np.array(c['mount_position_body_m'])
                u,v=c['width']//2,c['height']//2;forward=np.array(c['forward_axis_body']);up=np.array(c['up_axis_body']);right=np.cross(forward,up)
                ray=rotation@(forward+(u-c['cx'])/c['fx']*right-(v-c['cy'])/c['fy']*up)
                fixture=report['fixture_geometry'][index];front=np.array(fixture['position_m'])[0]-np.array(fixture['size_m'])[0]/2
                axial=(front-camera_pos[0])/ray[0];endpoint=camera_pos+axial*ray
                on_board=abs(endpoint[1]-fixture['position_m'][1])<fixture['size_m'][1]/2 and abs(endpoint[2]-fixture['position_m'][2])<fixture['size_m'][2]/2
                if not on_board:raise RuntimeError('selected diagnostic ray misses intended board')
                expected.append(float(axial));actual.append(float(data['depth'][v,u]));raw_hashes.append(hashlib.sha256(data['depth'].tobytes()).hexdigest())
        checks[name+'_body_pose_and_time_match_shared_physics']=bool(matched and camera_matched)
        errors=np.abs(np.array(expected)-np.array(actual));checks[name+'_measured_board_depth']=np.isfinite(actual).all() and errors.max()<.002
        center_data[name]=actual
        with np.load(local/'final_map.npz') as data:finals[name]={k:data[k].copy() for k in data.files}
        last=r['frames'][-1]
        with np.load(local/last['depth_evidence_path']) as data:
            checks[name+'_final_map_matches_last_fusion']=np.array_equal(data['state_after'],finals[name]['state']) and np.array_equal(data['sensor_seen_after'],finals[name]['sensor_seen'])
        measured=int(np.count_nonzero(finals[name]['sensor_seen'] & ~finals[name]['trusted_launch']))
        checks[name+'_novelty_count_not_duplicated']=measured==sum(f['fusion']['new_sensor_voxels'] for f in r['frames']) and measured>0
        details[name]=dict(frames=len(r['frames']),measured_nonprior_voxels=measured,occupied_cells=int(np.count_nonzero(finals[name]['state']==1)),
            first_center_depth_m=actual[0],last_center_depth_m=actual[-1],max_board_depth_error_m=float(errors.max()),raw_depth_sha256=raw_hashes)
    checks['distinct_camera_products']=all(a[1]!=b[1] and a[0]==b[0] for a,b in zip(frame_ids['drone_0'],frame_ids['drone_1']))
    checks['distinct_measured_depth_and_maps']=all(a!=b for a,b in zip(details['drone_0']['raw_depth_sha256'],details['drone_1']['raw_depth_sha256'])) and not np.array_equal(finals['drone_0']['sensor_seen'],finals['drone_1']['sensor_seen'])
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,cameras=details,min_peer_outer_gap_m=float(peer_gap.min()),min_obstacle_outer_gap_m=float(physical_gap.min()),
        max_tracking_error_m=float(np.linalg.norm(refs-pos,axis=-1).max()),frames=82,
        scope='two sensor-local real-depth maps from one physical clock; map exchange audited separately; no PPO collaboration',
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest())
    (directory/'shared_depth_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();r=audit(a.directory)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
