#!/usr/bin/env python3
"""Compare two completed bounded native vector runs; no learning-effect claim."""
import argparse,json
from pathlib import Path
import numpy as np


def summarize(directory):
    report=json.loads((directory/'report.json').read_text());worlds=[];observation_s=0.
    for i in range(report['num_envs']):
        r=json.loads((directory/f'env_{i}/report.json').read_text());observation_s+=sum(d['observation_wall_s'] for d in r['decisions'])
        with np.load(directory/f'env_{i}/training_rollout.npz') as f:worlds.append({k:f[k] for k in f.files})
    return report,worlds,observation_s


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    old,od,ot=summarize(a.before);new,nd,nt=summarize(a.after);comparison=[]
    for i,(x,y) in enumerate(zip(od,nd)):
        comparison.append(dict(env=i,actions_equal=bool(np.array_equal(x['action'],y['action'])),
            masks_equal=bool(np.array_equal(x['action_mask'],y['action_mask'])),
            max_reward_difference=float(np.max(np.abs(x['reward']-y['reward']))),
            tensors_exact={k:bool(np.array_equal(x[k],y[k])) for k in ('ego','candidates','map_patch','task_map','present','action_mask')}))
    result=dict(scope=__doc__,same_runtime_config=old['config']==new['config'],same_task_config=old['task_config']==new['task_config'],
        same_samples=old['metrics']['samples']==new['metrics']['samples'],before=old['metrics'],after=new['metrics'],
        sampling_and_update_speedup=old['metrics']['wall_s']/new['metrics']['wall_s'],
        selected_observation_wall_s_before=ot,selected_observation_wall_s_after=nt,selected_observation_speedup=ot/nt,
        world_comparison=comparison,note='Single completed run each; driver changed after reboot. Times exclude startup/shutdown and independent audit. Not a statistical learning comparison.')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
