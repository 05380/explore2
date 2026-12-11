#!/usr/bin/env python3
"""Visualize native single-drone task assignments and measured information."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    report=json.loads((args.directory/'report.json').read_text());mc=report['task_config']['map']
    origin=np.array(mc['origin']);extent=np.array(mc['shape'])*mc['resolution'];grid=report['task_config']['region_tasks']['grid_shape']
    width=extent/np.array(grid);episodes=report['episodes'];summaries=[]
    fig,axes=plt.subplots(2,len(episodes),figsize=(5*len(episodes),8),squeeze=False,layout='constrained')
    colors=['#277DA1','#8E5EA2','#E88D36'];lower=np.array(mc['surveyed_launch_min_m']);upper=np.array(mc['surveyed_launch_max_m'])
    for col,episode in enumerate(episodes):
        ep=episode['episode_id'];start=episode['start_time_s'];ax=axes[0,col]
        tasks=[a for a in report['assignments'] if a['assignment']['episode_id']==ep]
        for j,task in enumerate(tasks):
            for n,block_id in enumerate(task['assignment']['task_ids']):
                idx=np.array(np.unravel_index(block_id,grid));xy=origin+idx*width
                ax.add_patch(Rectangle(xy[:2],*width[:2],facecolor=colors[j%len(colors)],alpha=.2,
                    edgecolor=colors[j%len(colors)],label=f'{task["region_name"]} (v{task["assignment"]["version"]})' if n==0 else None))
        ax.add_patch(Rectangle(lower[:2],*(upper-lower)[:2],fill=False,ls='--',edgecolor='gray',label='surveyed launch'))
        rows=[r for r in report['trace'] if r['episode_id']==ep];points=np.array([r['position_m'] for r in rows])
        ax.plot(points[:,0],points[:,1],color='#E85946',lw=1.7,label='actual flight');ax.plot(*episode['initial_position_m'][:2],'k+',ms=8)
        ax.set(xlim=(origin[0]-1,origin[0]+extent[0]+1),ylim=(origin[1]-1,origin[1]+extent[1]+1),
            xlabel='world X (m)',ylabel='world Y (m)',title=f'{episode["phase"]} episode {col+1} | max excursion {episode["max_excursion_m"]:.2f} m')
        ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
        transitions=[t for t in report['transitions'] if t['episode_id']==ep]
        elapsed=np.array([t['end_time_s']-start for t in transitions]);total=np.cumsum([t['new_sensor_voxels'] for t in transitions])
        assigned=np.cumsum([t['assigned_new_sensor_voxels'] for t in transitions]);ax=axes[1,col]
        ax.plot(elapsed,total,label='all new sensed voxels',color='#555555')
        ax.plot(elapsed,assigned,label='new voxels in active task',color=colors[0]);ax.legend(fontsize=8)
        ax.set(xlabel='episode simulation time (s)',ylabel='cumulative voxel count');ax.grid(alpha=.2)
        for task in tasks[1:]:
            at=task['physics_time_s']-start;ax.axvline(at,color=colors[1],ls='--');ax.text(at+.15,.1*max(total),f'task -> {task["region_name"]}',rotation=90,fontsize=8)
        groups=[]
        for task in tasks:
            ver=task['assignment']['version'];ts=[t for t in transitions if t['assignment_version']==ver]
            groups.append(dict(region=task['region_name'],version=ver,decisions=len(ts),
                assigned_new_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),all_new_voxels=sum(t['new_sensor_voxels'] for t in ts),
                return_sum=sum(t['reward'] for t in ts),reason=task['assignment']['reason']))
        summaries.append(dict(episode_id=ep,phase=episode['phase'],tasks=groups,max_excursion_m=episode['max_excursion_m'],
            completed_view_goals=episode['completed_goals'],inside_launch_entire_episode=episode['longest_outside_launch_s']==0))
    fig.suptitle('Regional PPO interface verification | single drone | task transfer is diagnostic, not autonomous assistance',fontsize=13)
    fig.savefig(args.directory/'region_summary.png',dpi=160);plt.close(fig)
    result=dict(scope='independent episodes; voxel counts are not unique coverage across resets',episodes=summaries)
    (args.directory/'region_analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
