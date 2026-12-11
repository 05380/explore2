#!/usr/bin/env python3
"""Read-only WAIT analysis of full Isaac checkpoint evaluations."""
import argparse
import json
from pathlib import Path
import numpy as np


def analyze(root):
    cases={};checks={}
    for name in ['initial_nominal','pilot_nominal','final_nominal','initial_heldout','final_heldout']:
        p=root/'evaluations'/name;r=json.loads((p/'report.json').read_text());ts=r['transitions'];records=r['comparison_records']
        with np.load(p/'comparison_observations.npz') as d:
            mask=d['action_mask'].astype(bool);actions=d['action'];wait=actions==mask.shape[1]-1
            probs=np.array([x['selection']['selected_probability'] for x in records])[wait]
            components={k:sum(t['reward_components'].get(k,0.) for t in ts) for k in ts[0]['reward_components']}
            checks[name+'_reward_sum']=abs(sum(components.values())-sum(t['reward'] for t in ts))<1e-7
            checks[name+'_actions_match']=np.array_equal(actions,[t['action'] for t in ts])
            cases[name]=dict(wait_decisions=int(wait.sum()),wait_with_valid_pose=int(np.count_nonzero(wait & mask[:,:-2].any(1))),
                forced_wait=int(np.count_nonzero(wait & (mask.sum(1)==1))),wait_with_continue_available=int(mask[wait,-2].sum()),
                valid_poses_while_waiting_min=int(mask[wait,:-2].sum(1).min()) if wait.any() else None,
                chosen_wait_probability_min=float(probs.min()) if len(probs) else None,
                chosen_wait_probability_max=float(probs.max()) if len(probs) else None,
                chosen_wait_probability_last=float(probs[-1]) if len(probs) else None,
                reward_components=components,final_120s_sensor_novelty=sum(t['new_sensor_voxels'] for t in ts[-120:]),
                final_120s_new_connected=sum(t['first_certified_cells_this_step'] for t in ts[-120:]))
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,
        scope='Recorded greedy actions/probabilities only. Low WAIT probability becoming argmax motivates matched stochastic evaluation; reward sums do not establish causation.')
    (root/'wait_collapse_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();r=analyze(a.root)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
