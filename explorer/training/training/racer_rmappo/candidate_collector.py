"""Isaac process for synchronous, shared-policy sampling in independent worlds.

Each process owns one physics clock, camera, map and episode. It accepts frozen
candidate actions only; the central learner never receives scene geometry.
This is not a multi-drone mission or asynchronous/off-policy replay.
"""
from dataclasses import asdict
import time
import numpy as np
from multiprocessing.connection import Client
from .candidate_ppo import candidate_components,_audit_physics


def pack_observation(observation,*,include_candidate_ids=False):
    if observation is None:return None
    packed=dict(batch_id=observation.batch.batch_id,episode_id=observation.batch.episode_id,
        map_revision=observation.batch.map_revision,time_s=observation.time_s,
        tensors={k:np.array(v,copy=True) for k,v in observation.tensors.items()})
    if include_candidate_ids:
        packed['candidate_ids']=[p.candidate_id if p is not None else '' for p in observation.batch.slots]
    return packed


def run_candidate_collector(probe,cfg,task,mapper,capture,report,limits,output,*,socket_path,worker_id):
    import torch
    torch.set_num_threads(2)
    settings=task['parallel_collection'];observations=[];actions=[];versions=[];durations=[]
    guided=task['candidate_ppo'].get('rule_guidance') is not None
    def pack(value):return pack_observation(value,include_candidate_ids=guided)
    capture_seconds=0.
    def timed_capture(*args,**kwargs):
        nonlocal capture_seconds
        start=time.perf_counter();result=capture(*args,**kwargs);capture_seconds+=time.perf_counter()-start
        return result
    env_class,_=candidate_components(task)
    env=env_class(probe,task,mapper,timed_capture,limits,camera=cfg['camera'],
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=report,
        drone_id=f'collector_{worker_id}',phase='train')
    report.update(policy='parallel_on_policy_collector',ppo_connected=True,parallel_worker_id=worker_id,
        pass_scope='independent Isaac world collecting for one shared PPO; not swarm verification',
        exploration_success_demonstrated=False,collector_steps=[])
    observation=env.observe();last_version=0;step=0;clean_stop=False
    with Client(str(socket_path),family='AF_UNIX') as connection:
        connection.send(dict(kind='READY',worker_id=worker_id,observation=pack(observation)))
        while True:
            message=connection.recv();kind=message['kind']
            if kind=='STOP':
                clean_stop=step==settings['steps_per_worker'];break
            if kind=='RESET':
                if not env.done:raise ValueError('collector reset only allowed at an episode boundary')
                started=time.perf_counter();env.reset();observation=env.observe()
                connection.send(dict(kind='RESET',worker_id=worker_id,observation=pack(observation),wall_s=time.perf_counter()-started));continue
            if kind!='STEP' or message['sequence']!=step:raise ValueError('collector command sequence mismatch')
            version=message['policy_version']
            if type(version) is not int or version not in (last_version,last_version+1):raise ValueError('stale/skipped policy version')
            if message['batch_id']!=observation.batch.batch_id:raise ValueError('stale collector observation')
            action=message['action'];observation.resolve(action,message['batch_id'])
            started=time.perf_counter();capture_before=capture_seconds
            frozen=observation
            nxt,reward,terminal,truncated,info=env.step(action,message['batch_id'])
            elapsed=time.perf_counter()-started
            record=dict(sequence=step,policy_version=version,batch_id=message['batch_id'],
                env_step_wall_s=elapsed,sensor_fusion_recording_wall_s=capture_seconds-capture_before,
                next_observation_wall_s=env.last_observation_wall_s if nxt is not None else 0.)
            report['collector_steps'].append(record)
            observations.append(frozen);actions.append(action);versions.append(version);durations.append(elapsed)
            step+=1;last_version=version;observation=nxt
            connection.send(dict(kind='STEP',worker_id=worker_id,sequence=step-1,policy_version=version,
                observation=pack(nxt),reward=reward,terminated=terminal,truncated=truncated,
                info=info,profile=record))
            print(f'COLLECTOR worker={worker_id} step={step} policy={version} action={info["requested"]} '
                  f'new={info["new_sensor_voxels"]} stop={info["failure"]}',flush=True)
        if not env.done:report['episodes'][-1].update(end_time_s=env.now,collector_budget_ended=True)
        arrays={k:np.stack([o.tensors[k] for o in observations]) for k in observations[0].tensors}
        arrays.update(action=np.array(actions),policy_version=np.array(versions),
            batch_id=np.array([o.batch.batch_id for o in observations]),episode_id=np.array([o.batch.episode_id for o in observations]))
        np.savez_compressed(output/'training_rollout.npz',**arrays)
        _audit_physics(report,cfg,task,limits,probe)
        report['checks'].update(collector_budget_complete=clean_stop,
            exact_frozen_action_masks=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
            no_heuristic_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']),
            fixed_one_second_decisions=all(t['terminated'] or abs(t['elapsed_s']-1.)<1e-7 for t in report['transitions']))
        report['collector_summary']=dict(steps=step,worker_id=worker_id,env_step_wall_s=sum(durations),
            sensor_fusion_recording_wall_s=capture_seconds,independent_physics_world=True,shared_learner=True)
        report['passed']=bool(all(report['checks'].values()))
        connection.send(dict(kind='STOPPED',worker_id=worker_id,passed=report['passed'],summary=report['collector_summary']))
