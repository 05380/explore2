#!/usr/bin/env python3
"""Check completed PPO updates before resuming an interrupted vector run.

Checks archived behavior/successor values, reward reconstruction, completion,
and learner state. Does not certify a clean native exit or replay every raw
depth fusion/physics tick; the interrupted full segment stays unpassed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest
from racer_rmappo.vector_checkpoint import learner_contract,restore_vector_checkpoint
from audit_vector_candidate_ppo import audit_successors,OBSERVATION_KEYS
from audit_measured_reward import audit as audit_reward
from audit_task_completion import audit as audit_completion
from audit_resume_boundary import exact


def audit(directory,checkpoint,output):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    r=json.loads((directory/'report.json').read_text())
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    n=r['num_envs'];length=r['steps_per_update_per_world'];versions=len(r['updates']);used=versions*length
    checks={'checkpoint_at_completed_update':saved['train_steps']==r.get('initial_train_steps',0)+used*n,
        'saved_checkpoint_copy_exact':checkpoint.read_bytes()==(directory/f'checkpoint_{versions}.pt').read_bytes()}
    data=[];decisions=[];worlds=[]
    for i in range(n):
        d=directory/f'env_{i}';er=json.loads((d/'report.json').read_text())
        with np.load(d/'training_rollout.npz',allow_pickle=False) as a:data.append({k:a[k] for k in a.files})
        values=data[-1];ts=er['transitions'][:used];ds=er['decisions'][:used]
        checks[f'world_{i}_complete_prefix']=len(values['action'])>=used and len(ts)==used and len(ds)==used
        checks[f'world_{i}_native_scalars']=all(np.allclose(values[key][:used],[t[field] for t in ts],rtol=0,atol=1e-7)
            for key,field in [('reward','reward'),('elapsed','elapsed_s'),('terminated','terminated'),('truncated','truncated'),('action','action'),('assigned_new_sensor_voxels','assigned_new_sensor_voxels')])
        checks[f'world_{i}_native_identity']=all(np.array_equal(values[k][:used],[t[k] for t in ts]) for k in ('batch_id','episode_id','assignment_version'))
        checks[f'world_{i}_masks']=np.array_equal(values['action_mask'][:used],[d['action_mask'] for d in ds]) and all(values['action_mask'][j,int(a)] for j,a in enumerate(values['action'][:used]))
        checks[f'world_{i}_finite']=all(np.isfinite(v[:used]).all() for v in values.values() if v.dtype.kind not in 'US')
        checks[f'world_{i}_source_snapshot']=all(hashlib.sha256((d/'source_snapshot'/p).read_bytes()).hexdigest()==h for p,h in er['source_sha256'].items())
        rewards=audit_reward(d);completion=audit_completion(d)
        checks[f'world_{i}_independent_reward']=rewards['passed']
        checks[f'world_{i}_independent_completion']=completion['passed']
        worlds.append(dict(env_id=i,saved_rows=len(values['action']),used_rows=used,
            reward=rewards,completion=completion))
        decisions.append(er['decisions']+er.get('successor_observations',[]))
        print(json.dumps(dict(event='PREFIX_WORLD_AUDITED',world=i,reward=rewards['passed'],completion=completion['passed'])),flush=True)
    replays=[]
    for version in range(versions):
        model,meta=load_checkpoint(directory/f'checkpoint_{version}.pt',expected_schema=r['task_config']['schema'])
        after,_=load_checkpoint(directory/f'checkpoint_{version+1}.pt',expected_schema=r['task_config']['schema'])
        indices=list(range(version*length,(version+1)*length))
        inputs={k:torch.as_tensor(np.stack([d[k][j] for j in indices for d in data])) for k in OBSERVATION_KEYS}
        values=lambda key:np.asarray([d[key][j] for j in indices for d in data])
        with torch.no_grad():dist,v=model(inputs)
        log_error=float(np.max(np.abs(dist.log_prob(torch.as_tensor(values('action'))).numpy()-values('old_logp'))))
        value_error=float(np.max(np.abs(v.numpy()-values('value'))))
        successors=audit_successors(data,indices,model,decisions)
        checks[f'policy_{version}_step_count']=meta['train_steps']==r.get('initial_train_steps',0)+version*length*n
        checks[f'policy_{version}_behavior']=log_error<=2e-5 and value_error<=2e-5
        checks[f'policy_{version}_successors']=successors['passed']
        checks[f'policy_{version}_versions']=bool(np.all(values('policy_version')==version))
        checks[f'policy_{version}_parameters_changed']=parameter_digest(model)!=parameter_digest(after)
        replays.append(dict(version=version,samples=length*n,logprob_max_error=log_error,value_max_error=value_error,successors=successors))
    cfg=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion_isaac.yaml').read_text())
    task=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion.yaml').read_text())
    cfg['scene']['spawn_position_m']=task['scene_override']['spawn_position_m'];cfg['scene']['obstacles']=task['scene_override']['obstacles']
    task['candidate_ppo'].update(episode_steps=120,rollout_steps=768,minibatch_size=128)
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    contract=learner_contract(cfg,task,vehicle,n)
    model,opt,meta=restore_vector_checkpoint(checkpoint,contract,task['schema'])
    checks['resume_model_exact']=exact(model.state_dict(),saved['model'])
    checks['resume_optimizer_exact']=exact(opt.state_dict(),saved['optimizer'])
    checks['resume_torch_rng_exact']=torch.equal(torch.get_rng_state(),saved['native_vector_state']['rng']['torch_cpu'])
    checks['current_contract_exact']=contract==saved['native_vector_state']['contract']
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},scope=__doc__,
        checkpoint=str(checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        saved_train_steps=meta['train_steps'],used_samples=used*n,unused_samples=sum(len(d['action'])-used for d in data),
        worlds=worlds,policy_replay=replays,interrupted_full_segment_passed=False,
        full_raw_depth_and_physics_replay=False)
    (output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],checks=result['checks'],used_samples=used*n)),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.directory,a.checkpoint,a.output);raise SystemExit(0 if r['passed'] else 2)
