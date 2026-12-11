#!/usr/bin/env python3
"""Plot audited native evaluation evidence; no smoothed or simulated results."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root,kind):
    if kind=='sampling':
        summary=json.loads((root/'sampling_comparison.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
        paths={'Greedy (same weights)':Path(protocol['baseline']),**{f'Sampled seed {seed}':root/f'sampled_{seed}' for seed in protocol['sampling_seeds']}}
        title='Same trained weights | 360 s corridor evaluation | camera 0.2-5 m'
    elif kind=='c0-direct':
        summary=json.loads((root/'comparison.json').read_text())
        paths={'Initial network':root/'initial','PPO +512':root/'final'}
        title='C0 direct-anchor recheck | same 32 s task | yaw observation only'
    else:
        summary=json.loads((root/'course_summary.json').read_text())
        paths={'Rule feasibility':root/'rule','Initial network':root/'initial','PPO +512':root/'final'}
        title='C0: active observation at fixed position | 32 s | not outward exploration'
    if not summary['passed']:raise ValueError('refuse to plot an unaudited comparison as final evidence')
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    colors=['#707d89','#187b70','#bc553f'];waits=[];labels=[]
    for (label,path),color in zip(paths.items(),colors):
        r=json.loads((path/'report.json').read_text());ts=r['transitions'];time=np.cumsum([t['elapsed_s'] for t in ts])
        axes[0].plot(time,np.cumsum([t['new_sensor_voxels'] for t in ts]),color=color,label=label)
        if kind=='sampling':
            values=np.cumsum([t['first_certified_cells_this_step'] for t in ts]);ylabel='First certified connected cells'
        else:
            goals=[g for g in r['goals'] if g['completed'] and g['status']=='OBSERVED']
            values=[len({round(g['pose']['yaw_rad'],5) for g in goals if g['end_time_s']<=t['end_time_s']+1e-7}) for t in ts]
            ylabel='Distinct completed view headings'
        axes[1].plot(time,values,color=color,label=label);waits.append(sum(t['requested']=='WAIT' for t in ts));labels.append(label)
    for ax in axes[:2]:ax.grid(alpha=.2);ax.set_xlabel('Simulated time (s)');ax.legend(fontsize=8)
    axes[0].set_ylabel('New measured nonprior voxels');axes[1].set_ylabel(ylabel)
    bars=axes[2].bar(labels,waits,color=colors);axes[2].bar_label(bars);axes[2].set_ylabel('WAIT decisions');axes[2].tick_params(axis='x',labelsize=8)
    axes[2].set_ylim(0,max(1,max(waits))*1.15);fig.suptitle(title,fontsize=11)
    target=root/('sampling_comparison.png' if kind=='sampling' else 'c0_comparison.png');fig.savefig(target,dpi=160);plt.close(fig);return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--kind',choices=['sampling','c0','c0-direct'],required=True);a=p.parse_args();print(plot(a.root,a.kind))
