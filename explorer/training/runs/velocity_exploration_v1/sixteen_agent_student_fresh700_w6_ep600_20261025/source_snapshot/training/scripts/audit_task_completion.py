#!/usr/bin/env python3
"""Reconstruct strict small-task completion from raw captured map states.

Uses no runtime completion helper: settled arrival is reconstructed from native
telemetry and certificates, then every sensor frame is counted independently.
Not a whole-scene, building-interior or multi-drone completion claim.
"""
import argparse,bisect,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,UNKNOWN
from audit_measured_reward import reconstruct_arrivals



def external_joint_timeout(directory, transition):
    """Cross-check an exogenous timeout against a naturally ending peer.

    The aggregate vector auditor independently audits every peer's actual
    termination/completion too; a self-declared barrier alone is insufficient.
    """
    reasons=('PEER_EPISODE_RESET_BARRIER','PEER_CONTROL_BARRIER')
    if transition.get('truncation_reason') not in reasons:return False
    parent=directory.parent/'report.json'
    if not parent.exists():return False
    root=json.loads(parent.read_text())
    if root.get('reset_mode')!='joint_on_any_episode_end':return False
    if transition['truncation_reason']=='PEER_CONTROL_BARRIER' and root.get('control_barrier_protocol')!='joint_control_boundary_v1':return False
    sources=transition.get('barrier_sources',[])
    if not sources or len(set(sources))!=len(sources):return False
    barriers=[b for b in root.get('reset_barriers',[]) if math.isclose(b['time_s'],transition['end_time_s'],abs_tol=1e-7,rel_tol=0)]
    if len(barriers)!=1 or sources!=barriers[0]['sources']:return False
    for source in sources:
        if type(source) is not int or not 0<=source<root['num_envs'] or directory.name==f'env_{source}':return False
        peer_path=directory.parent/f'env_{source}/report.json'
        if not peer_path.exists():return False
        peer=json.loads(peer_path.read_text())
        ends=[t for t in peer['transitions'] if math.isclose(t['end_time_s'],transition['end_time_s'],abs_tol=1e-7,rel_tol=0)]
        if len(ends)!=1:return False
        end=ends[0]
        natural=(end['terminated'] and (end.get('successful') or end.get('failure') is not None))
        if end['truncated'] and end.get('truncation_reason') not in reasons:
            count=sum(t['episode_id']==end['episode_id'] and t['end_time_s']<=end['end_time_s'] for t in peer['transitions'])
            natural |= count>=peer['task_config']['candidate_ppo']['episode_steps']
        if not natural:return False
    return True


def audit(directory):
    r=json.loads((directory/'report.json').read_text());task=r['task_config'];cfg=task['task_completion']
    if task['schema']!='exploration_task_completion_ppo_v5':raise ValueError('v5 completion report required')
    if cfg['version'] not in ('observed_task_completion_v1','observed_task_completion_v2'):raise ValueError('unknown completion version')
    mc=task['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    shape=tuple(task['region_tasks']['grid_shape']);vox=np.asarray(spec.shape)//shape
    ids=np.ravel_multi_index(tuple(np.indices(spec.shape)//vox[:,None,None,None]),shape)
    block=vox*spec.resolution;failures=[];summaries=[];all_status=[];by_batch={}
    def check(label,ok):
        if not ok:failures.append(label)
    def equal(a,b):
        return set(a)==set(b) and all(math.isclose(v,b[k],rel_tol=0,abs_tol=1e-7) if isinstance(v,float) else v==b[k] for k,v in a.items())
    for ep in r['episodes']:
        name=ep['episode_id'];assignments=[a['assignment'] for a in r['assignments'] if a['assignment']['episode_id']==name]
        check(name+':single_assignment',len(assignments)==1);a=assignments[0];mask=np.isin(ids,a['task_ids']);total=int(mask.sum())
        cells=np.array(np.unravel_index(a['task_ids'],shape)).T;lo=np.array(spec.origin)+cells*block;hi=lo+block
        def inside(p):return bool(np.any(np.all((np.asarray(p)>=lo)&(np.asarray(p)<hi),axis=1)))
        arrivals=reconstruct_arrivals(r,ep,spec,directory=directory)
        times=[e['time_s'] for e in arrivals if inside(e['actual_position_m']) and inside(r['goals'][e['goal_index']]['pose']['position_m'])]
        first=min(times,default=math.inf);frames=[f for f in r['frames'] if f['stamp']['episode_id']==name]
        since=None;previous_revision=None;previous_task_state=None;history=[];ht=[]
        for i,f in enumerate(frames):
            with np.load(directory/f['depth_evidence_path']) as d:
                state=d['state_after'];seen=d['sensor_seen_after'];rev=int(d['map_revision_after']);stamp=float(d['time_s'])
                observed=int(np.count_nonzero(mask&seen));classified=int(np.count_nonzero(mask&seen&(state!=UNKNOWN)))
                unknown=int(np.count_nonzero(mask&(state==UNKNOWN)))
            arrived=i>0 and stamp>first+1e-8  # fusion precedes the arrival hook on the same frame
            fresh=bool(i>0 and f['fusion']['accepted'] and f['fusion']['valid_rays']>0 and rev>previous_revision
                       and abs(f['stamp']['time_s']-stamp)<1e-6)
            task_state=state[mask]
            classification_changed=bool(previous_task_state is not None and np.any(task_state!=previous_task_state))
            fully_classified=classified==total
            ready=arrived and fresh and fully_classified
            if cfg['version']=='observed_task_completion_v2':ready=ready and not classification_changed
            if not ready:since=None
            elif since is None:since=stamp
            stable=0. if since is None else stamp-since
            complete=ready and stable+1e-7>=cfg['stable_seconds']
            status=dict(task_cells=total,observed_cells=observed,observed_classified_cells=classified,unknown_cells=unknown,
                observed_classified_fraction=classified/total,arrived=arrived,stable_seconds=stable,complete=complete,
                reason='COMPLETE' if complete else 'NOT_ARRIVED' if not arrived else 'STALE_SENSOR' if not fresh else 'UNRESOLVED_VOLUME' if not fully_classified else
                'CLASSIFICATION_CHANGED' if cfg['version']=='observed_task_completion_v2' and classification_changed else 'VERIFYING')
            if cfg['version']=='observed_task_completion_v2':status['classification_changed']=classification_changed
            history.append(status);ht.append(stamp);previous_revision=rev;previous_task_state=task_state.copy()
            if i:all_status.append(dict(status,episode_id=name,time_s=stamp,map_revision=rev,assignment_version=a['version']))
        ts=[t for t in r['transitions'] if t['episode_id']==name];successes=0
        for index,t in enumerate(ts):
            status=history[bisect.bisect_right(ht,t['end_time_s']+1e-8)-1]
            latest=ht[bisect.bisect_right(ht,t['end_time_s']+1e-8)-1]
            expected=bool(status['complete'] and abs(latest-t['end_time_s'])<1e-6 and t['failure'] is None)
            check(t['batch_id']+':successful',t['successful']==expected)
            check(t['batch_id']+':terminal',t['terminated']==(expected or t['failure'] is not None))
            external=external_joint_timeout(directory,t)
            if t.get('truncation_reason') in ('PEER_EPISODE_RESET_BARRIER','PEER_CONTROL_BARRIER'):check(t['batch_id']+':external_barrier',external)
            check(t['batch_id']+':timeout',t['truncated']==(not t['terminated'] and (index+1>=task['candidate_ppo']['episode_steps'] or external)))
            check(t['batch_id']+':end_status',equal(status,t['task_completion']))
            check(t['batch_id']+':success_bonus',t['reward_components']['task_completion']==cfg['success_bonus']*expected)
            check(t['batch_id']+':failure_penalty',t['reward_components']['terminal_failure']==(-10 if t['failure'] is not None else 0))
            if t['terminated'] or t['truncated']:check(name+':stopped_at_first_end',index==len(ts)-1)
            successes+=expected
            pre=history[bisect.bisect_right(ht,t['start_time_s']+1e-8)-1]
            by_batch[t['batch_id']]=[pre['observed_classified_fraction'],min(pre['stable_seconds']/cfg['stable_seconds'],1.)]
        check(name+':success_once',successes<=1)
        if ts[-1]['terminated'] or ts[-1]['truncated']:
            check(name+':episode_status',ep['successful']==bool(successes) and ep['terminated']==ts[-1]['terminated'] and ep['truncated']==ts[-1]['truncated'])
        summaries.append(dict(episode_id=name,successful=bool(successes),decisions=len(ts),settled_arrival_s=first if times else None,
            end_time_s=ts[-1]['end_time_s'],final_status=history[-1]))
    logged=r['task_completion_checks'];check('all_sensor_frames_checked',len(logged)==len(all_status))
    check('every_frame_independent_reconstruction',len(logged)==len(all_status) and all(equal(a,b) for a,b in zip(all_status,logged)))
    saved=directory/('comparison_observations.npz' if (directory/'comparison_observations.npz').exists() else 'training_rollout.npz')
    with np.load(saved) as d:
        check('v5_ego_width',d['ego'].shape[1]==54)
        check('causal_completion_observation',all(np.array_equal(d['ego'][i,-2:],np.array(by_batch[str(b)],np.float32)) for i,b in enumerate(d['batch_id'])))
    result=dict(passed=not failures,failures=failures,scope=__doc__,episodes=summaries,frames_reconstructed=len(all_status),
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (directory/'task_completion_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();r=audit(a.directory)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
