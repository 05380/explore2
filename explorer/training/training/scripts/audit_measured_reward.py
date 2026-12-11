#!/usr/bin/env python3
"""Independently reconstruct progress reward from captured maps and goal events.

No runtime reward helper or runtime reachability ledger is used. The graph is
rebuilt from captured observed maps with the existing safety geometry; no scene
truth or candidate predicted gain enters this audit or the reward.
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib,json,math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import routing_start,clearance_mask,_reachable
from racer_rmappo.native_trajectory import VehicleLimits,ObservedMapGeometry


def reconstruct_arrivals(report,episode,spec,directory=None):
    """Find physical arrivals from control traces; never trust stored bonuses."""
    name=episode['episode_id'];task=report['task_config'];ex=task['execution'];cfg=task['exploration_reward']
    frames={round(f['stamp']['time_s'],8):f for f in report['frames'] if f['stamp']['episode_id']==name}
    trajectories={p['trajectory']['trajectory_id']:p['trajectory'] for p in report['plans'] if p.get('trajectory') is not None}
    rows=[r for r in report['trace'] if r['episode_id']==name]
    clearance=VehicleLimits.from_config(report['vehicle']).obstacle_center_distance+task['planning']['tracking_margin_m'] if directory is not None else None
    arrivals=[]
    for i,g in enumerate(report['goals']):
        if g['episode_id']!=name:continue
        trajectory=trajectories[g['trajectory_id']];end=trajectory['start_time_s']+trajectory['duration_s']
        target=g['pose'];position=target['position_m'];yaw=target['yaw_rad']
        for row in rows:
            stamp=row['time_s']
            if (stamp<end or stamp<g['start_time_s'] or stamp>g.get('end_time_s',math.inf)+1e-8
                    or row['mode']!='EXECUTING' or row['trajectory_id']!=g['trajectory_id']
                    or round(stamp,8) not in frames):continue
            error=abs(math.atan2(math.sin(row['yaw_rad']-yaw),math.cos(row['yaw_rad']-yaw)))
            if (math.dist(row['position_m'],position)<=ex['goal_position_tolerance_m']
                    and error<=ex['goal_yaw_tolerance_rad'] and row['speed_mps']<=ex['max_arrival_speed_mps']
                    and row['up_z']>=math.cos(.2) and row['finite'] and not row['collision'] and not row['out_of_bounds']):
                frame=frames[round(stamp,8)]
                if directory is not None:
                    with np.load(directory/frame['depth_evidence_path']) as data:
                        snapshot=MapSnapshot(spec,name,int(data['map_revision_after']),float(data['time_s']),data['state_after'],data['sensor_seen_after'],data['trusted_launch'])
                    # Arrival is after the reference endpoint; revalidate its hold
                    # on this exact observed map, as the controller must do.
                    endpoint=trajectory['position_controls'][-1]
                    if ObservedMapGeometry(snapshot).clearance(endpoint,clearance+.01)<clearance:continue
                arrivals.append((stamp,i,spec.index(position),row,frame));break
    initial=spec.index(episode['initial_position_m']);seen={initial};count=0;events=[]
    for stamp,i,cell,row,frame in sorted(arrivals,key=lambda a:(a[0],a[1])):
        reason=('INITIAL_CELL' if cell==initial else 'REPEATED_CELL' if cell in seen else
                'EPISODE_CAP' if count>=cfg['max_arrivals_per_episode'] else 'FIRST_ARRIVAL')
        seen.add(cell);credited=reason=='FIRST_ARRIVAL';count+=int(credited)
        events.append(dict(goal_index=i,target_cell=list(cell),credited=credited,reason=reason,
            episode_credited_arrivals=count,time_s=stamp,map_revision=frame['fusion']['revision'],actual_position_m=row['position_m']))
    return events


def audit(directory):
    report_path=directory/'report.json';r=json.loads(report_path.read_text());task=r['task_config']
    config=task.get('exploration_reward');versioned=config is not None
    arrival=versioned and config.get('version')=='measured_progress_arrival_v2'
    required={'version','connected_weight_per_m3','voluntary_abandon_cost'}
    if arrival:required|={'arrival_bonus','max_arrivals_per_episode'}
    if versioned and (config.get('version') not in ('measured_progress_v1','measured_progress_arrival_v2')
            or set(config)!=required):raise ValueError('unknown reward protocol')
    mc,pc=task['map'],task['planning'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    limits=VehicleLimits.from_config(r['vehicle']);clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    from audit_reference_bounds import reference_bounds
    bounds=reference_bounds(r)
    recovery=pc.get('continuous_start_recovery',False)
    routing_kwargs=dict(start_clearance_m=clearance if recovery else None,bounds=bounds)
    potential=task.get('task_potential')
    if potential is not None:
        if set(potential)!={'version','weight','distance_scale_m'} or potential['version']!='assigned_region_potential_v1':
            raise ValueError('unknown task potential protocol')
        shape=tuple(task['region_tasks']['grid_shape'])
        block_size=np.array(spec.shape)*spec.resolution/shape
        if task['region_tasks'].get('diagnostic_eval_transfer'):
            raise ValueError('task potential v1 forbids assignment transfers')
    failures=[];reconstructed={};episode_summary=[]
    if task.get('task_completion') is not None:
        from audit_task_completion import audit as audit_completion
        if not audit_completion(directory)['passed']:failures.append('independent_task_completion')
    def check(label,condition):
        if not condition:failures.append(label)
    for ep in r['episodes']:
        name=ep['episode_id'];frames=[f for f in r['frames'] if f['stamp']['episode_id']==name]
        ft=[f['stamp']['time_s'] for f in frames];rows=[x for x in r['trace'] if x['episode_id']==name];rt=[x['time_s'] for x in rows]
        ts=[t for t in r['transitions'] if t['episode_id']==name];goals=[(i,g) for i,g in enumerate(r['goals']) if g['episode_id']==name]
        @lru_cache(maxsize=32)
        def snap(i):
            with np.load(directory/frames[i]['depth_evidence_path']) as d:
                return MapSnapshot(spec,name,int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch'])
        def pos(t):
            i=bisect_right(rt,t+1e-8)-1
            return rows[i]['position_m'] if i>=0 else ep['initial_position_m']
        initial=snap(0);safe=clearance_mask(initial,clearance,bounds,mode=pc['clearance_mode'])
        ever=set(_reachable(initial,safe,ep['initial_position_m'],**routing_kwargs)[0]);initial_count=len(ever)
        check(name+':initial_graph',ever==set(map(tuple,ep['initial_feedback_connected_indices'])))
        # These are all graph refresh points: frozen observation, start/finish
        # of executed goals, and transition reward/end (including terminal).
        events={ep['start_time_s'],*[o['time_s'] for o in r['feedback_observations'] if o['episode_id']==name],
                *[x['time_s'] for x in r['execution_feedback'] if x['episode_id']==name],
                *[g['start_time_s'] for _,g in goals],*[t['end_time_s'] for t in ts]}
        totals=[];times=[];key=None
        for t in sorted(events):
            s=snap(bisect_right(ft,t+1e-8)-1);position=pos(t);newkey=(s.revision,routing_start(s,clearance_mask(s,clearance,bounds,mode=pc['clearance_mode']),position,**routing_kwargs) if recovery else spec.index(position))
            if newkey!=key:
                safe=clearance_mask(s,clearance,bounds,mode=pc['clearance_mode'])
                ever.update(_reachable(s,safe,position,**routing_kwargs)[0]);key=newkey
            times.append(t);totals.append(len(ever)-initial_count)
        def total(t):return totals[bisect_right(times,t+1e-8)-1]
        arrival_events=reconstruct_arrivals(r,ep,spec,directory=directory) if arrival else []
        if arrival:
            by_goal={e['goal_index']:e for e in arrival_events}
            for i,g in goals:check(f'{name}:arrival_goal_{i}',g.get('first_arrival')==by_goal.get(i))
        assignments=[x['assignment'] for x in r.get('assignments',[]) if x['assignment']['episode_id']==name]
        if potential is not None:
            check(name+':fixed_assignment',len(assignments)==1)
            assignment=assignments[0]
            blocks=np.array(np.unravel_index(assignment['task_ids'],shape)).T
            lower=np.asarray(spec.origin)+blocks*block_size
            upper=lower+block_size
            def distance(point):
                return float(np.linalg.norm(np.maximum(np.maximum(lower-point,np.asarray(point)-upper),0.),axis=1).min())
        for t in ts:
            begin,end=t['start_time_s'],t['end_time_s'];delta=total(end)-total(begin)
            wait=[i for i,g in goals if g['status']=='WAIT' and math.isclose(g['end_time_s'],begin,abs_tol=1e-8) and g['start_time_s']<=begin]
            switches=[i for i,g in goals if g['status']=='SWITCHED' and math.isclose(g['end_time_s'],begin,abs_tol=1e-8) and g['start_time_s']<=begin]
            check(t['batch_id']+':single_voluntary_event',len(wait)<=1 and len(switches)<=1 and not(wait and switches))
            check(t['batch_id']+':wait_requested',not wait or t['requested']=='WAIT')
            check(t['batch_id']+':switch_event',bool(switches)==t['switched'])
            check(t['batch_id']+':ledger_delta',delta==t['first_certified_cells_this_step'] and total(end)==t['reachability']['episode_new_connected_cells'])
            weights=task['region_tasks']['reward'];cost=config['voluntary_abandon_cost'] if versioned else .1
            parts=dict(time=-.02*t['elapsed_s'],travel=-.02*t['path_length_m'],target_switch=-cost*bool(switches),
                       planner_failure=-.2*t['planner_failed'],safety_override=-.2*(t['safety_overrides']>0),terminal_failure=-10*(t['terminated'] and not t.get('successful',False)),
                       assigned_information=weights['assigned_weight']*t['assigned_new_sensor_voxels']/500.,
                       shared_information=weights['shared_weight']*t['new_sensor_voxels']/500.)
            if versioned:
                parts.update(voluntary_wait_abandonment=-cost*len(wait),connected_progress=config['connected_weight_per_m3']*delta*spec.resolution**3)
                expected=dict(version=config['version'],map_revision=snap(bisect_right(ft,end+1e-8)-1).revision,
                    initial_connected_cells=initial_count,total_new_before=total(begin),total_new_after=total(end),
                    first_connected_cells=delta,first_connected_volume_m3=delta*spec.resolution**3,wait_abandoned_goal_indices=wait)
                if arrival:
                    events=[e for e in arrival_events if begin<e['time_s']<=end+1e-8]
                    count=sum(e['credited'] for e in events)
                    parts['candidate_arrival']=config['arrival_bonus']*count
                    expected.update(arrival_events=events,credited_arrivals=count)
                check(t['batch_id']+':recorded_progress_details',t.get('measured_progress_reward')==expected)
            if potential is not None:
                before_m,after_m=distance(pos(begin)),distance(pos(end))
                phi_before=1.-min(before_m/potential['distance_scale_m'],1.)
                phi_observed_after=1.-min(after_m/potential['distance_scale_m'],1.)
                phi_after=0. if t['terminated'] else phi_observed_after
                discount=task['candidate_ppo']['gamma']**t['elapsed_s']
                value=potential['weight']*(discount*phi_after-phi_before)
                parts['task_potential']=value
                expected=dict(version=potential['version'],distance_before_m=before_m,distance_after_m=after_m,
                    potential_before=phi_before,observed_potential_after=phi_observed_after,successor_potential=phi_after,
                    discount=discount,terminated=t['terminated'],reward=value,assignment_version=assignment['version'])
                actual=t.get('task_potential_reward',{})
                check(t['batch_id']+':potential_details',set(actual)==set(expected) and all(
                    math.isclose(v,actual[k],rel_tol=0,abs_tol=1e-8) if isinstance(v,float) else actual[k]==v
                    for k,v in expected.items()))
                check(t['batch_id']+':potential_assignment',t['assignment_version']==assignment['version'] and t['task_ids']==assignment['task_ids'])
            if task.get('task_completion') is not None:
                parts['task_completion']=task['task_completion']['success_bonus']*int(t.get('successful',False))
            value=sum(parts.values());reconstructed[t['batch_id']]=value
            check(t['batch_id']+':reward',math.isclose(t['reward'],value,rel_tol=0,abs_tol=1e-8))
            check(t['batch_id']+':components',set(parts)==set(t['reward_components']) and all(math.isclose(v,t['reward_components'][k],rel_tol=0,abs_tol=1e-8) for k,v in parts.items()))
        episode_summary.append(dict(episode_id=name,phase=ep['phase'],new_connected_cells=len(ever)-initial_count,
                                    voluntary_wait_abandonments=sum(g['status']=='WAIT' for _,g in goals)))
    result=dict(scope=__doc__,passed=not failures,failures=failures,version=config['version'] if versioned else 'legacy_region_v1',
                source_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                episodes=episode_summary,transition_rewards=reconstructed)
    (directory/'measured_reward_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();r=audit(a.directory)
    print(json.dumps({k:v for k,v in r.items() if k!='transition_rewards'},indent=2));raise SystemExit(0 if r['passed'] else 2)
