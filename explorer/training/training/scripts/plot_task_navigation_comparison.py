#!/usr/bin/env python3
"""Plot two actual rule rollouts; not a PPO learning curve or single-factor ablation."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle


def plot(before,after,output):
    reports=[json.loads((p/'report.json').read_text()) for p in (before,after)]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    colors=['#777777','#1976B3'];labels=['Previous rule rollout','Task-entry rule rollout']
    task=reports[1]['task_config'];region=task['region_tasks']['regions'][task['region_tasks']['evaluation_region']]
    ax=axes[0];lo,hi=region['lower'],region['upper']
    ax.add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],facecolor='#F4D35E',alpha=.3,label='Assigned task'))
    for obstacle in task['scene_override']['obstacles']:
        if obstacle.get('shape')=='cylinder':
            x,y,_=obstacle['position_m'];ax.add_patch(Circle((x,y),obstacle['size_m'][0]/2,color='#587D3E'))
    for r,c,label in zip(reports,colors,labels):
        pts=np.asarray([row['position_m'] for row in r['trace']]);ax.plot(pts[:,0],pts[:,1],color=c,label=label,lw=1.7)
        ts=r['transitions'];t=np.array([v['end_time_s']-r['episodes'][0]['start_time_s'] for v in ts])
        axes[1].plot(t,np.cumsum([v['assigned_new_sensor_voxels'] for v in ts]),color=c,label=label)
        axes[2].plot(t,np.cumsum([v['new_sensor_voxels'] for v in ts]),color=c,label=label)
    ax.scatter([0],[0],c='black',marker='x',s=40,label='Start')
    arrivals=reports[1].get('task_arrivals',[])
    for event in arrivals:
        x,y,_=event['actual_position_m'];ax.scatter([x],[y],c='#D1495B',marker='*',s=130,zorder=5,label='Settled task arrival')
        for panel in axes[1:]:panel.axvline(event['time_s']-reports[1]['episodes'][0]['start_time_s'],c='#D1495B',ls='--',lw=1)
    ax.set(xlabel='x (m)',ylabel='y (m)',title='Actual flight, 20 m outdoor scene',xlim=(-10,10),ylim=(-10,10));ax.set_aspect('equal');ax.legend(fontsize=7,loc='lower left')
    axes[1].set(xlabel='Simulation time (s)',ylabel='First-observed task voxels',title='Assigned-area information (0.5 m voxels)')
    axes[2].set(xlabel='Simulation time (s)',ylabel='First-observed global voxels',title='Global information')
    for panel in axes:panel.grid(alpha=.18)
    axes[1].legend(fontsize=8)
    fig.suptitle('Same scene and 96 s budget; candidate + diagnostic rule changes; no PPO updates',fontsize=11)
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plot(a.before,a.after,a.output)
