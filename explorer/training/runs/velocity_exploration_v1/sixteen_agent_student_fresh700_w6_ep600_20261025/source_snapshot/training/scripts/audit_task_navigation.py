#!/usr/bin/env python3
"""Verify v4 task-entry proposals and arrival phase against captured observations.

Graph membership comes from same-time depth maps, and settled arrivals are
reconstructed from physical telemetry and current-map certificates. Arrival
is not regional completion or evidence of a trained PPO policy.
"""
import argparse,bisect,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import clearance_mask,_reachable
from racer_rmappo.native_trajectory import VehicleLimits
from audit_measured_reward import reconstruct_arrivals


def audit(directory):
    r=json.loads((directory/'report.json').read_text());task=r['task_config'];mc=task['map'];pc=task['planning']
    if task['schema'] not in ('exploration_task_navigation_ppo_v4','exploration_task_completion_ppo_v5'):raise ValueError('v4/v5 report required')
    ego_dim=54 if task['schema']=='exploration_task_completion_ppo_v5' else 52
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    shape=np.asarray(task['region_tasks']['grid_shape']);block=np.asarray(spec.shape)*spec.resolution/shape
    limits=VehicleLimits.from_config(r['vehicle']);clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    from audit_reference_bounds import reference_bounds
    bounds=reference_bounds(r)
    failures=[];all_events=[];audited_proposals=0;local_opportunities=0;phase_changes=[]
    def check(label,ok):
        if not ok:failures.append(label)
    for ep in r['episodes']:
        name=ep['episode_id'];assignments=[a['assignment'] for a in r['assignments'] if a['assignment']['episode_id']==name]
        check(name+':single_fixed_assignment',len(assignments)==1);assignment=assignments[0]
        cells=np.array(np.unravel_index(assignment['task_ids'],tuple(shape))).T
        lower=np.asarray(spec.origin)+cells*block;upper=lower+block
        def inside(point):return bool(np.any(np.all((np.asarray(point)>=lower)&(np.asarray(point)<upper),axis=1)))
        arrivals=reconstruct_arrivals(r,ep,spec,directory=directory)
        task_events=[e for e in arrivals if inside(e['actual_position_m']) and inside(r['goals'][e['goal_index']]['pose']['position_m'])]
        expected=[]
        if task_events:
            e=task_events[0];expected=[dict(episode_id=name,assignment_version=assignment['version'],goal_index=e['goal_index'],
                time_s=e['time_s'],map_revision=e['map_revision'],actual_position_m=e['actual_position_m'],
                target_position_m=r['goals'][e['goal_index']]['pose']['position_m'])]
        recorded=[e for e in r['task_arrivals'] if e['episode_id']==name]
        check(name+':settled_arrival_exact',recorded==expected);all_events.extend(expected)
        first=expected[0]['time_s'] if expected else math.inf
        logs=[o for o in r['task_navigation_observations'] if o['episode_id']==name]
        check(name+':logged_phase_exact',all(o['arrived']==(o['time_s']+1e-8>=first) for o in logs))
        by_batch={o['batch_id']:o for o in logs}
        frames=[f for f in r['frames'] if f['stamp']['episode_id']==name];ft=[f['stamp']['time_s'] for f in frames]
        trace=[t for t in r['trace'] if t['episode_id']==name];tt=[t['time_s'] for t in trace]
        for d in [d for d in r['decisions'] if d['episode_id']==name]:
            f=frames[bisect.bisect_right(ft,d['time_s']+1e-8)-1]
            with np.load(directory/f['depth_evidence_path']) as x:
                snap=MapSnapshot(spec,name,int(x['map_revision_after']),float(x['time_s']),x['state_after'],x['sensor_seen_after'],x['trusted_launch'])
            i=bisect.bisect_right(tt,d['time_s']+1e-8)-1;position=trace[i]['position_m'] if i>=0 else ep['initial_position_m']
            safe=clearance_mask(snap,clearance,bounds,mode=pc['clearance_mode'])
            parents,distances=_reachable(snap,safe,position,start_clearance_m=clearance if pc.get('continuous_start_recovery') else None,bounds=bounds)
            entries=[c for c in parents if inside(spec.center(c))]
            local=[c for c in entries if distances[c]<=pc['local_route_m']]
            nav=by_batch[d['batch']['batch_id']];poses=[p for p in d['batch']['slots'] if p]
            proposals=[p for p in poses if p['candidate_id'].startswith('task_')]
            check(d['batch']['batch_id']+':reachable_task_count',nav['reachable_task_cells']==len(entries))
            check(d['batch']['batch_id']+':proposal_quota',len(proposals)<=task['task_navigation']['slots'] and len(proposals)==nav['proposed_task_poses'])
            check(d['batch']['batch_id']+':inside_count',sum(inside(p['position_m']) for p in proposals)==nav['proposed_inside_task_poses'])
            if local:
                local_opportunities+=1
                check(d['batch']['batch_id']+':local_entry_offered',any(inside(p['position_m']) for p in proposals))
            for p in proposals:
                audited_proposals+=1;cell=spec.index(p['position_m'])
                check(d['batch']['batch_id']+':safe_route_'+p['candidate_id'],cell in parents and safe[cell]
                    and math.isclose(p['path_length_m'],distances[cell],abs_tol=1e-8)
                    and p['path_length_m']<=pc['local_route_m']+1e-8)
        saved=directory/('comparison_observations.npz' if (directory/'comparison_observations.npz').exists() else 'training_rollout.npz')
        with np.load(saved) as x:
            check(name+':v4_shape',x['ego'].shape[1]==ego_dim)
            for i,batch in enumerate(x['batch_id']):
                if str(batch) in by_batch:
                    o=by_batch[str(batch)]
                    check(str(batch)+':saved_phase_exact',x['ego'][i,51]==float(o['time_s']+1e-8>=first))
                    check(str(batch)+':valid_entry_count',int(np.sum(x['action_mask'][i,:-2] & (x['candidates'][i,:,14]>0)))==o['valid_inside_task_poses'])
    result=dict(passed=not failures,scope=__doc__,failures=failures,
        proposed_task_poses_audited=audited_proposals,decisions_with_local_reachable_task=local_opportunities,
        settled_task_arrivals=all_events,entered_and_settled=bool(all_events),
        region_completion_proven=False,ppo_learning_proven=False,
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (directory/'task_navigation_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();r=audit(a.directory)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
