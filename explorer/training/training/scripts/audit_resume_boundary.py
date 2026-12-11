#!/usr/bin/env python3
"""Verify a saved native run resumed the exact model, Adam state and Torch RNG."""
import argparse,hashlib,json
from pathlib import Path
import torch


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def audit(directory):
    summary=json.loads((directory/'summary.json').read_text())
    old=torch.load(directory/'resume_policy.pt',map_location='cpu',weights_only=True)
    new=torch.load(directory/'initial_policy.pt',map_location='cpu',weights_only=True)
    resume=summary['resume'];checks=dict(
        source_file_exact=hashlib.sha256((directory/'resume_policy.pt').read_bytes()).hexdigest()==resume['checkpoint_sha256'],
        model_exact=exact(old['model'],new['model']),optimizer_exact=exact(old['optimizer'],new['optimizer']),
        rng_exact=exact(old['parallel_state']['torch_rng_state'],new['parallel_state']['torch_rng_state']),
        cumulative_steps_exact=old['train_steps']==new['train_steps']==summary['initial_train_steps'],
        learning_origin_preserved=exact(old.get('learning_origin'),new.get('learning_origin')),
        training_settings_unchanged=exact({k:v for k,v in old['training_config'].items() if k!='total_steps'},{k:v for k,v in new['training_config'].items() if k!='total_steps'}),
        task_assignment_unchanged=exact(old['region_config'],new['region_config']),
        action_and_execution_contract_unchanged=exact({k:v for k,v in old['interface_config'].items() if k!='parallel_collection'},{k:v for k,v in new['interface_config'].items() if k!='parallel_collection'}),
        fresh_physics_episodes_explicit=not resume['simulator_state_restored'] and resume['fresh_episodes_required'])
    result=dict(passed=all(checks.values()),checks=checks,initial_cumulative_steps=old['train_steps'],
        scope='Exact learning state continuation; physics and observed maps restart in fresh episodes.')
    (directory/'resume_boundary_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();r=audit(a.directory);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
