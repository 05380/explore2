#!/usr/bin/env python3
"""Independently reconstruct v3 feedback from captured maps, frames and telemetry."""
import argparse,bisect,json,math,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE
from racer_rmappo.exploration_planning import routing_start,clearance_mask,_reachable,ObservationPose
from racer_rmappo.active_observation import missing_clearance_support,first_unknown_cells
from racer_rmappo.native_trajectory import VehicleLimits


def audit(directory):
    r=json.loads((directory/'report.json').read_text());task=r['task_config'];mc=task['map'];pc=task['planning'];camera=r['config']['camera']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    limits=VehicleLimits.from_config(r['vehicle']);clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    from audit_reference_bounds import reference_bounds
    bounds=reference_bounds(r)
    recovery=pc.get('continuous_start_recovery',False)
    routing_kwargs=dict(start_clearance_m=clearance if recovery else None,bounds=bounds)
    episodes={e['episode_id']:e for e in r['episodes']}
    frames={ep:[f for f in r['frames'] if f['stamp']['episode_id']==ep] for ep in episodes}
    rows={ep:[row for row in r['trace'] if row['episode_id']==ep] for ep in episodes}
    times={ep:[f['stamp']['time_s'] for f in fs] for ep,fs in frames.items()}
    failures=[]
    def check(name,condition):
        if not condition:failures.append(name)
    def frame_at(ep,t):return frames[ep][bisect.bisect_right(times[ep],t+1e-8)-1]
    @lru_cache(maxsize=192)
    def snapshot(ep,sequence):
        f=next(f for f in frames[ep] if f['stamp']['sequence']==sequence)
        with np.load(directory/f['depth_evidence_path']) as d:
            return MapSnapshot(spec,ep,int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch'])
    def snap_at(ep,t):return snapshot(ep,frame_at(ep,t)['stamp']['sequence'])
    def position_at(ep,t):
        prior=[row for row in rows[ep] if row['time_s']<=t+1e-8]
        return prior[-1]['position_m'] if prior else episodes[ep]['initial_position_m']
    events=[]
    for item in r['execution_feedback']:events.append((item['episode_id'],item['time_s'],0,item))
    for item in r['feedback_observations']:events.append((item['episode_id'],item['time_s'],1,item))
    ledgers={};totals={ep:[] for ep in episodes}
    for ep,e in episodes.items():
        initial=snap_at(ep,e['start_time_s']);safe=clearance_mask(initial,clearance,bounds,mode=pc['clearance_mode'])
        connected=set(_reachable(initial,safe,e['initial_position_m'],**routing_kwargs)[0])
        check('initial_known_graph',connected==set(map(tuple,e['initial_feedback_connected_indices'])))
        ledgers[ep]=dict(ever=set(connected),current=set(connected),initial=len(connected),last=set(),key=(initial.revision,routing_start(initial,safe,e['initial_position_m'],**routing_kwargs) if recovery else spec.index(e['initial_position_m'])))
        totals[ep].append((e['start_time_s'],0))
    graph_ok=True
    for ep,t,kind,item in sorted(events,key=lambda x:(x[0],x[1],x[2])):
        s=snap_at(ep,t);position=position_at(ep,t);ledger=ledgers[ep];key=(s.revision,routing_start(s,clearance_mask(s,clearance,bounds,mode=pc['clearance_mode']),position,**routing_kwargs) if recovery else spec.index(position))
        check('feedback_revision_matches_captured_map',s.revision==item['map_revision'])
        if key!=ledger['key']:
            safe=clearance_mask(s,clearance,bounds,mode=pc['clearance_mode']);current=set(_reachable(s,safe,position,**routing_kwargs)[0])
            ledger.update(current=current,last=current-ledger['ever'],key=key);ledger['ever'].update(current)
        total=len(ledger['ever'])-ledger['initial'];totals[ep].append((t,total))
        if kind==1:
            g=item['graph'];expected=dict(current_connected_cells=len(ledger['current']),initial_connected_cells=ledger['initial'],
                episode_new_connected_cells=total,last_new_connected_cells=len(ledger['last']),
                current_connected_volume_m3=len(ledger['current'])*spec.resolution**3,
                episode_new_connected_volume_m3=total*spec.resolution**3,last_new_connected_volume_m3=len(ledger['last'])*spec.resolution**3)
            graph_ok &= g==expected
    check('observed_reachability_and_episode_dedup',graph_ok)
    def total_at(ep,t):
        return max((count for time,count in totals[ep] if time<=t+1e-8),default=0)
    stride=task['sensor']['pixel_stride'];rays=len(range(0,camera['height'],stride))*len(range(0,camera['width'],stride))
    @lru_cache(maxsize=256)
    def support_at_start(ep,start,pose_id):
        goal=next(g for g in r['goals'] if g['episode_id']==ep and g['pose']['candidate_id']==pose_id and math.isclose(g['start_time_s'],start,abs_tol=1e-8))
        s=snap_at(ep,start);p=ObservationPose(**goal['pose']);safe=clearance_mask(s,clearance,bounds,mode=pc['clearance_mode'])
        weights,_,_,_=missing_clearance_support(s,safe,position_at(ep,start),clearance,bounds,pc['clearance_mode'],recovery)
        return tuple(sorted(first_unknown_cells(s,p,camera)&weights.keys()))
    records_ok=True;records_audited=0
    for result in [*r['execution_feedback'],*[o['active'] for o in r['feedback_observations'] if o['active'] is not None]]:
        ep=result['episode_id'];start=result['start_time_s'];end=result['time_s'];records_audited+=1
        goal=next(g for g in r['goals'] if g['episode_id']==ep and math.isclose(g['start_time_s'],start,abs_tol=1e-8))
        plan=next(p for p in r['plans'] if p.get('trajectory') and p['trajectory']['trajectory_id']==goal['trajectory_id'])
        check('feedback_refers_to_executed_goal',np.allclose(result['position_m'],goal['pose']['position_m']) and abs(result['yaw_rad']-goal['pose']['yaw_rad'])<1e-8)
        fs=[f for f in frames[ep] if start+1e-8<f['stamp']['time_s']<=end+1e-8 and f['fusion']['accepted']]
        controls=[row for row in rows[ep] if start+1e-8<row['time_s']<=end+1e-8 and row.get('fusion',{}).get('accepted')]
        def settled(row):
            error=abs(math.atan2(math.sin(row['yaw_rad']-goal['pose']['yaw_rad']),math.cos(row['yaw_rad']-goal['pose']['yaw_rad'])))
            tr=plan['trajectory'];finish=tr['start_time_s']+tr['duration_s'] if 'duration_s' in tr else tr.get('end_time_s')
            if finish is None:
                # Serialized spline knot domain is absolute time in this implementation.
                finish=tr['start_time_s']+tr['knots'][-tr['degree']-1]
            return (row['mode']=='EXECUTING' and row['time_s']>=finish and math.dist(row['position_m'],goal['pose']['position_m'])<=task['execution']['goal_position_tolerance_m'] and
                error<=task['execution']['goal_yaw_tolerance_rad'] and row['speed_mps']<=task['execution']['max_arrival_speed_mps'] and row['up_z']>=math.cos(.2))
        settled_rows=[row for row in controls if settled(row)]
        s=snap_at(ep,end);support=support_at_start(ep,start,goal['pose']['candidate_id'])
        resolved=sum(s.state[c]==FREE and s.sensor_seen[c] for c in support)
        valid=sum(f['fusion']['valid_rays'] for f in fs);settled_valid=sum(row['fusion']['valid_rays'] for row in settled_rows)
        ints=dict(accepted_frames=len(fs),valid_rays=valid,rays_per_frame=rays,settled_frames=len(settled_rows),settled_valid_rays=settled_valid,
            new_sensor_voxels=sum(f['fusion']['new_sensor_voxels'] for f in fs),support_cells_at_start=len(support),
            support_cells_measured_free=int(resolved),newly_connected_cells=total_at(ep,end)-total_at(ep,start))
        floats=dict(valid_ray_fraction=valid/max(len(fs)*rays,1),settled_valid_ray_fraction=settled_valid/max(len(settled_rows)*rays,1),
            resolved_free_support_fraction=resolved/max(len(support),1),duration_s=end-start,
            newly_connected_volume_m3=ints['newly_connected_cells']*spec.resolution**3)
        records_ok &= all(result[k]==v for k,v in ints.items()) and all(math.isclose(result[k],v,abs_tol=1e-8) for k,v in floats.items()) and tuple(map(tuple,result['support_indices']))==support
        if result['outcome'] is not None:records_ok &= result['outcome']==goal['status']
    check('all_finished_and_active_results_reconstructed',records_ok)
    # Independently re-encode the appended scalars, using only already-finished
    # records; compare saved actor inputs, not just debug log presence.
    def vector(record):
        if record is None:return np.zeros(12,np.float32)
        why=record['outcome'];return np.asarray([1.,why=='OBSERVED',why=='NO_VALID_DEPTH',why=='NO_MAP_UPDATE',
            why not in ('OBSERVED','NO_VALID_DEPTH','NO_MAP_UPDATE'),record['valid_ray_fraction'],record['settled_valid_ray_fraction'],
            record['new_sensor_voxels']/500.,record['resolved_free_support_fraction'],math.log1p(record['newly_connected_volume_m3']),min(record['duration_s']/30.,1.),record['settled_frames']>0],np.float32)
    obs_logs={o['batch_id']:o for o in r['feedback_observations']};decisions={d['batch']['batch_id']:d for d in r['decisions']}
    saved_files=[p for name in ('training_rollout.npz','evaluation_rollout.npz','diagnostic_observations.npz','comparison_observations.npz') if (p:=directory/name).exists()]
    tensor_ok=True;causal=True;saved_count=0
    phase_extra={'exploration_task_navigation_ppo_v4':1,'exploration_task_completion_ppo_v5':3}.get(task.get('schema'),0)
    for path in saved_files:
        with np.load(path) as data:
            for i,batch_id in enumerate(data['batch_id']):
                o=obs_logs[str(batch_id)];d=decisions[str(batch_id)];t=o['time_s'];ep=o['episode_id'];saved_count+=1
                # WAIT/SWITCH can finish a goal at the exact decision timestamp,
                # AFTER the observation was frozen. Use its recorded history
                # boundary, then independently check clock and decision ordering.
                episode_results=[v for v in r['execution_feedback'] if v['episode_id']==ep]
                count=o['completed_feedback_records'];available=episode_results[:count]
                causal &= 0<=count<=len(episode_results)
                causal &= all(v['time_s']<=t+1e-8 for v in available)
                causal &= all(v['time_s']>=t-1e-8 for v in episode_results[count:])
                causal &= not any(math.isclose(v['time_s'],t,abs_tol=1e-8) and
                    v['outcome'] in ('WAIT','SWITCHED','PLAN_REJECTED') for v in available)
                expected=np.zeros((64,12),np.float32)
                for j,pose in enumerate(d['batch']['slots']):
                    if pose is None:continue
                    old=[v for v in available if math.dist(v['position_m'],pose['position_m'])<.6 and abs(math.atan2(math.sin(v['yaw_rad']-pose['yaw_rad']),math.cos(v['yaw_rad']-pose['yaw_rad'])))<.4]
                    expected[j]=vector(max(old,key=lambda v:v['time_s']) if old else None)
                a=o['active'];active=np.zeros(8,np.float32) if a is None else np.asarray([1.,a['accepted_frames']>0,a['valid_ray_fraction'],a['new_sensor_voxels']/500.,a['resolved_free_support_fraction'],math.log1p(a['newly_connected_volume_m3']),a['settled_valid_ray_fraction'],a['settled_frames']>0],np.float32)
                g=o['graph'];ego=np.r_[vector(max(available,key=lambda v:v['time_s']) if available else None),active,
                    [math.log1p(g[k]) for k in ('current_connected_volume_m3','episode_new_connected_volume_m3','last_new_connected_volume_m3')]].astype(np.float32)
                if not task['execution_feedback']['enabled']:expected[:]=0.;ego[:]=0.
                tensor_ok &= (data['ego'].shape[1]==51+phase_extra and
                    np.array_equal(expected,data['candidates'][i,:,20:]) and np.array_equal(ego,data['ego'][i,28:51]))
                causal &= all(v['map_revision']<=o['map_revision'] for v in available)
    check('saved_actor_feedback_exact_and_ablation_honored',tensor_ok);check('actor_feedback_causal_same_episode',causal)
    reward_config=task.get('exploration_reward')
    if reward_config is None:
        check('no_feedback_reward_terms',all(not any('support' in key or 'connected' in key or 'feedback' in key for key in t['reward_components']) for t in r['transitions']))
    else:
        check('declared_measured_reward_version',reward_config.get('version') in ('measured_progress_v1','measured_progress_arrival_v2'))
        check('arrival_term_matches_declared_version',all(('candidate_arrival' in t['reward_components'])==(reward_config.get('version')=='measured_progress_arrival_v2') for t in r['transitions']))
        check('only_declared_connected_reward_term',all({key for key in t['reward_components'] if 'support' in key or 'connected' in key or 'feedback' in key}=={'connected_progress'} for t in r['transitions']))
    result=dict(scope=__doc__,passed=not failures,failures=failures,finished_results=len(r['execution_feedback']),
        finished_and_active_records_audited=records_audited,saved_actor_observations=saved_count,
        feedback_enabled=task['execution_feedback']['enabled'],checks=dict(reachability=graph_ok,results=records_ok,actor_tensors=tensor_ok,causal=causal),
        episode_first_certified_cells={ep:len(v['ever'])-v['initial'] for ep,v in ledgers.items()})
    (directory/'execution_feedback_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();raise SystemExit(audit(a.directory))
