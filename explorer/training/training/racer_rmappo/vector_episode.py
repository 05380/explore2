"""Joint reset barrier for independent worlds with unequal episode endings.

A peer ending does not mean this world's task succeeded. Ongoing worlds get
an external time-limit truncation with their genuine pre-reset successor.
"""


class PeerEpisodeBarrier(Exception):
    """Finalize a paused transition at the current shared physics boundary."""


def training_safety_checks(report):
    """Planning rejection is a learnable failure; physical safety stays strict.

    Preserve no_safety_abort=False in the report instead of claiming a failed
    episode was safe/successful. Only explicit rejected brakes qualify here.
    """
    checks={k:v for k,v in report['checks'].items() if k!='no_safety_abort'}
    failures=[t for t in report['transitions'] if t['terminated'] and not t.get('successful',False)]
    checks['only_recorded_planning_failures']=all(
        t.get('failure')=='NO_SAFE_BRAKE' and not t['truncated'] and
        t['reward_components']['terminal_failure']==-10. and
        any(p['kind']=='BRAKE' and p.get('episode_id')==t['episode_id'] and
            p.get('rejected_at_time_s')==t['end_time_s'] and
            p.get('trajectory') is None and p.get('certificate',{}).get('passed') is False
            for p in report['plans']) for t in failures)
    return checks


def finish_joint_episode(envs, results):
    if len(envs)!=len(results) or not results:raise ValueError('environment/result count mismatch')
    ended=[i for i,r in enumerate(results) if r[2] or (r[3] and r[-1].get('truncation_reason')!='PEER_CONTROL_BARRIER')]
    if not ended:return results,[]
    end_times=[r[-1]['end_time_s'] for r in results]
    if max(end_times)-min(end_times)>1e-7:raise ValueError('joint barrier requires the same physical boundary')
    result=[]
    for i,(env,row) in enumerate(zip(envs,results)):
        nxt,reward,terminated,truncated,info=row
        if info.get('truncation_reason')=='PEER_CONTROL_BARRIER':info['barrier_sources']=ended
        if not terminated and not truncated:
            if nxt is None:raise ValueError('external truncation needs a real successor')
            truncated=True;env.done=True
            info.update(truncated=True,truncation_reason='PEER_EPISODE_RESET_BARRIER',barrier_sources=ended)
            env.report['episodes'][-1].update(end_time_s=info['end_time_s'],terminated=False,truncated=True,
                successful=False,truncation_reason='PEER_EPISODE_RESET_BARRIER')
        result.append((nxt,reward,terminated,truncated,info))
    return result,ended
