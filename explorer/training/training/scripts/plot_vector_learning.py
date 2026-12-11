#!/usr/bin/env python3
"""Plot recorded vector PPO updates, without importing simulation libraries."""
import argparse
import csv
import json
from pathlib import Path


def saved_history(directory,stop_at=None,visited=None):
    """Follow explicit resume lineage, excluding unselected later checkpoints."""
    directory=directory.resolve();visited=set() if visited is None else visited
    if directory in visited:raise ValueError('cyclic checkpoint history')
    visited.add(directory)
    protocol_path=directory/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    initial=protocol.get('initial_train_steps',0);history=[]
    checkpoint=Path(protocol.get('history_parent_checkpoint',protocol.get('initialization','')))
    if initial and checkpoint.is_absolute() and checkpoint.is_file():
        parent_run=next((p for p in checkpoint.parents if (p/'protocol.json').is_file()),None)
        if parent_run is None:raise ValueError('resume checkpoint has no source run protocol')
        history=saved_history(parent_run,initial,visited)
    rows=json.loads((directory/'progress.json').read_text())
    for r in rows:
        total=r['initial_train_steps']+r['completed_samples']
        if stop_at is not None and total>stop_at:continue
        history.append(dict(r,source_run=str(directory),flight_bound_protocol=protocol.get('flight_bound_protocol','historical_reference_bounds')))
    return history


def plot(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=saved_history(directory)
    if not rows:
        raise ValueError('no saved PPO update to plot')
    samples=[r['initial_train_steps']+r['completed_samples'] for r in rows]
    if any(b<=a for a,b in zip(samples,samples[1:])):
        raise ValueError('saved step counts must increase')
    exported=[]
    for r,total in zip(rows,samples):
        row={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        row['saved_total_steps']=total
        for key,value in r['latest_update'].items():
            if isinstance(value,dict):row.update({f'ppo_{key}_{k}':v for k,v in value.items()})
            else:row['ppo_'+key]=value
        row.update({'reward_'+k:v for k,v in r.get('mean_reward_components',{}).items()})
        row.update({'action_count_'+k:v for k,v in r.get('action_counts',{}).items()})
        exported.append(row)
    keys=sorted({k for r in exported for k in r})
    with (directory/'training_updates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(exported)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    fields=[('Mean reward / real step',[r['mean_reward'] for r in rows]),
        ('Mean new assigned voxels / step',[r['mean_assigned_new_sensor_voxels'] for r in rows]),
        ('Policy entropy',[r['latest_update']['entropy'] for r in rows]),
        ('Value loss',[r['latest_update']['value_loss'] for r in rows])]
    for ax,(label,values) in zip(axes.flat,fields):
        ax.plot(samples,values,marker='o',ms=3,color='#277da1')
        ax.set(xlabel='Saved real environment steps',ylabel=label)
        ax.grid(alpha=.25)
    protocol=json.loads((directory/'protocol.json').read_text())
    fig.suptitle(f"PPO history | current sampling: {protocol.get('worlds',4)} independent Isaac worlds | no evaluation success claim")
    temporary=directory/'training_progress.partial.png'
    fig.savefig(temporary,dpi=450)
    fig.savefig(directory/'training_progress.svg')
    plt.close(fig)
    temporary.replace(directory/'training_progress.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    plot(parser.parse_args().directory.resolve())
