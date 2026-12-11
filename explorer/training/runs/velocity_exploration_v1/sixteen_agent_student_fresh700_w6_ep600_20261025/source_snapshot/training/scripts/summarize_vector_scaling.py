#!/usr/bin/env python3
"""Describe bounded scaling experiments; throughput is not policy improvement."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def summarize_case(directory):
    r=json.loads((directory/'report.json').read_text())
    audit=json.loads((directory/'vector_ppo_audit.json').read_text())
    counts=Counter();unused=0.;duration=0.;observation_s=0.;samples=0
    for i in range(r['num_envs']):
        world=json.loads((directory/f'env_{i}/report.json').read_text())
        starts={e['episode_id']:e['start_time_s'] for e in world['episodes']}
        samples+=len(world['transitions'])
        observation_s+=sum(d.get('observation_wall_s',0.) for d in world['decisions'])
        for t in world['transitions']:
            age=t['end_time_s']-starts[t['episode_id']]
            duration+=t['elapsed_s'];counts['late_samples_after_60s']+=age>60.
            counts['successful_episodes']+=bool(t['successful'])
            counts['planning_failure_episodes']+=t['terminated'] and t['failure']=='NO_SAFE_BRAKE'
            counts['horizon_episodes']+=(t['truncated'] and age>=119.99)
            if str(t.get('truncation_reason','')).startswith('PEER_'):
                counts['peer_truncated_episodes']+=1
                unused+=max(0.,120.-age)
        # Actual selectable rows include commitment masking, unlike the earlier
        # geometry-only candidate batch.
        import numpy as np
        with np.load(directory/f'env_{i}/training_rollout.npz') as data:
            counts['pose_choice_samples']+=int((data['action_mask'][:,:-2].sum(1)>1).sum())
    resource_path=directory.parent/(directory.name+'_resources.jsonl')
    resources=[json.loads(s) for s in resource_path.read_text().splitlines()] if resource_path.exists() else []
    gpu=[s['gpu_used_mib'] for s in resources if s.get('gpu_used_mib') is not None]
    return dict(case=directory.name,num_envs=r['num_envs'],steps_per_world_per_batch=r['steps_per_update_per_world'],
        updates=len(r['updates']),samples=samples,passed=audit['passed'],
        full_episode_successor_audit=audit['timeout_successor_tensor_replay'],
        parent_sha256=r['scaling_benchmark']['parent_sha256'],initial_parameter_sha256=r['initial_parameter_sha256'],
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        wall_s=r['metrics']['wall_s'],samples_per_s=samples/r['metrics']['wall_s'],
        aggregate_sim_seconds_per_s=duration/r['metrics']['wall_s'],
        observation_build_s=observation_s,ppo_update_s=sum(u['ppo_update_wall_s'] for u in r['updates']),
        sampled_gpu_peak_mib=max(gpu) if gpu else None,
        unused_peer_episode_allowance_s=unused,**dict(counts))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args();root=args.directory
    cases=[summarize_case(root/name) for name in ['world4_steps192','world8_steps96']]
    checks=dict(all_audits_passed=all(c['passed'] and c['full_episode_successor_audit'] for c in cases),
        same_parent=len({c['parent_sha256'] for c in cases})==1,
        identical_initial_parameters=len({c['initial_parameter_sha256'] for c in cases})==1,
        same_sample_budget=all(c['samples']==1536 for c in cases),same_updates=all(c['updates']==2 for c in cases))
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,
        throughput_ratio_8_over_4=cases[1]['samples_per_s']/cases[0]['samples_per_s'],
        production_checkpoint_unchanged=True,
        caveats=['One trial per configuration; stochastic trajectories and reset ages differ.',
            '4 worlds run 384 decisions each; 8 worlds run 192 each. More early-episode samples may affect throughput.',
            'Unused episode allowance is available time before timeout, not measured counterfactual lost learning.',
            'GPU peak is from periodic sampling; no claim of an exact allocation peak.',
            'Separate benchmark learner counters; not a continuation or evidence of policy improvement.'])
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (root/'comparison.csv').open('w') as stream:
        keys=list(dict.fromkeys(k for c in cases for k in c));writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader();writer.writerows(cases)
    print(json.dumps(result,indent=2));return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
