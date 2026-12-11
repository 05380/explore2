#!/usr/bin/env python3
"""Query all selectors on identical recorded inputs; never a rollout result."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.region_benchmark import select_region_rule
from racer_rmappo.region_policy import RegionActorCritic,SCHEMA
from racer_rmappo.candidate_ppo import load_checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    root=args.directory;torch.set_num_threads(2);torch.manual_seed(7)
    models={'untrained':RegionActorCritic().eval()}
    reference=json.loads((root/'ppo/report.json').read_text())
    models['ppo'],metadata=load_checkpoint(reference['comparison_checkpoint']['path'],expected_schema=SCHEMA)
    models['ppo'].eval();result={}
    for arm in ('rule','untrained','ppo'):
        report=json.loads((root/arm/'report.json').read_text())
        arrays=np.load(root/arm/'comparison_observations.npz',allow_pickle=False)
        keys=[k for k in arrays.files if k not in ('action','batch_id')]
        with torch.no_grad():
            tensors={k:torch.from_numpy(arrays[k]) for k in keys}
            choices={name:model(tensors)[0].probs.argmax(-1).numpy() for name,model in models.items()}
        choices['rule']=[]
        for i,d in enumerate(report['decisions']):
            slots=[SimpleNamespace(**p) if p else None for p in d['batch']['slots']]
            obs=SimpleNamespace(tensors={k:arrays[k][i] for k in keys},batch=SimpleNamespace(slots=slots))
            choices['rule'].append(select_region_rule(obs)[0])
        rows=[];t=arrays['candidates'];mask=arrays['action_mask']
        for i,d in enumerate(report['decisions']):
            outside=np.array([p is not None and bool(np.any((np.array(p['position_m'])<np.array(report['task_config']['map']['surveyed_launch_min_m']))|
                (np.array(p['position_m'])>np.array(report['task_config']['map']['surveyed_launch_max_m'])))) for p in d['batch']['slots']])
            entry=dict(step=i+1,has_valid_outward_pose=bool(np.any(mask[i,:64]&outside)),selections={})
            for name,actions in choices.items():
                action=int(actions[i]);assert mask[i,action]
                entry['selections'][name]=dict(action=action,kind='POSE' if action<64 else ('CONTINUE' if action==64 else 'WAIT'),
                    outside_launch=bool(outside[action]) if action<64 else False,
                    task_progress_m=float(t[i,action,16]*8) if action<64 else 0.)
            rows.append(entry)
        metrics={}
        for name in choices:
            selected=[row['selections'][name] for row in rows]
            metrics[name]=dict(poses=sum(x['kind']=='POSE' for x in selected),waits=sum(x['kind']=='WAIT' for x in selected),
                continues=sum(x['kind']=='CONTINUE' for x in selected),outward_pose_choices=sum(x['outside_launch'] for x in selected),
                advancing_pose_choices=sum(x['kind']=='POSE' and x['task_progress_m']>1e-6 for x in selected),
                recorded_action_replay_matches=bool(np.array_equal(choices[name],arrays['action'])) if name==arm else None)
        result[arm]=dict(valid_outward_observations=sum(x['has_valid_outward_pose'] for x in rows),metrics=metrics,rows=rows)
    result=dict(scope='same saved inputs; alternative choices were NOT executed; no counterfactual success claim',
                checkpoint_train_steps=metadata['train_steps'],data=result)
    (root/'same_observation_choices.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v['metrics'] for k,v in result['data'].items()},indent=2))
    assert all(result['data'][name]['metrics'][name]['recorded_action_replay_matches'] for name in ('rule','untrained','ppo'))


if __name__=='__main__':main()
