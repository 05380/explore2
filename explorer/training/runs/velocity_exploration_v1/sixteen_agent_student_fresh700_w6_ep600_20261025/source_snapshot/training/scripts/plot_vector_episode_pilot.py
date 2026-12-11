#!/usr/bin/env python3
"""Visualize first native episodes: task progress and reward versus simulation time.

This is a rollout diagnostic, not a reward-versus-training-steps learning curve.
Worlds are independent. Counts are not fused multi-drone coverage.
"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    parent=json.loads((a.directory/'report.json').read_text());reports=[json.loads((a.directory/f'env_{i}/report.json').read_text()) for i in range(parent['num_envs'])]
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained');xy,coverage,returns,distance=axes.flat
    task=parent['task_config'];mc=task['map'];lo=np.asarray(mc['surveyed_launch_min_m']);hi=np.asarray(mc['surveyed_launch_max_m'])
    xy.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],fill=False,ls='--',edgecolor='gray',label='launch prior'))
    region=task['region_tasks']['regions'][task['region_tasks']['training_region_cycle'][0]];rl=np.asarray(region['lower']);rh=np.asarray(region['upper'])
    xy.add_patch(Rectangle(rl[:2],*(rh-rl)[:2],color='#6abf85',alpha=.2,label='assigned task'))
    for obstacle in parent['config']['scene']['obstacles']:
        if obstacle.get('shape') in ('sphere','cylinder'):
            xy.add_patch(Circle(obstacle['position_m'][:2],max(obstacle['size_m'][:2])/2,facecolor='#639663',alpha=.2))
    summaries=[];colors=['#1976b5','#de742c','#8350ac','#168d88']
    for i,r in enumerate(reports):
        ep=r['episodes'][0];name=ep['episode_id'];start=ep['start_time_s'];color=colors[i]
        trace=[t for t in r['trace'] if t['episode_id']==name];ts=[t for t in r['transitions'] if t['episode_id']==name]
        points=np.array([t['position_m'] for t in trace]);times=np.array([t['time_s']-start for t in trace]);label=f'world {i}'
        xy.plot(points[:,0],points[:,1],color=color,lw=1.5,label=label);xy.scatter(*points[-1,:2],color=color,s=20)
        status=[t for t in r['task_completion_checks'] if t['episode_id']==name]
        coverage.plot([t['time_s']-start for t in status],[t['observed_classified_fraction'] for t in status],color=color,label=label)
        returns.plot([t['end_time_s']-start for t in ts],np.cumsum([t['reward'] for t in ts]),color=color,label=label)
        delta=np.maximum(np.maximum(rl-points,points-rh),0.);distance.plot(times,np.linalg.norm(delta,axis=1),color=color,label=label)
        arrivals=[t['time_s']-start for t in r.get('task_arrivals',[]) if t['episode_id']==name]
        terms=sorted(set(k for t in ts for k in t['reward_components']))
        summaries.append(dict(world=i,episode_id=name,decisions=len(ts),successful=ep.get('successful',False),
            terminated=ep.get('terminated',False),truncated=ep.get('truncated',False),end_reason=ep.get('truncation_reason'),
            settled_task_arrival_s=min(arrivals) if arrivals else None,max_x_m=float(points[:,0].max()),
            max_excursion_m=float(np.linalg.norm(points-np.asarray(ep['initial_position_m']),axis=1).max()),
            return_sum=float(sum(t['reward'] for t in ts)),assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),
            final_task_status=ts[-1]['task_completion'],reward_sums={k:sum(t['reward_components'].get(k,0.) for t in ts) for k in terms}))
    xy.set(xlabel='X (m)',ylabel='Y (m)',title='Actual paths in separate 20 m outdoor worlds',xlim=(-10,10),ylim=(-10,10));xy.set_aspect('equal')
    coverage.set(xlabel='Episode simulation time (s)',ylabel='Observed and classified fraction',title='Assigned task map (fraction alone is not completion)',ylim=(0,1.03))
    returns.set(xlabel='Episode simulation time (s)',ylabel='Cumulative actual reward',title='Reward during the first rollout, before PPO update')
    distance.set(xlabel='Episode simulation time (s)',ylabel='Distance to assigned region (m)',title='Actual task approach')
    for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Native four-world full-episode pilot | not a learning curve',fontsize=13)
    fig.savefig(a.directory/'episode_diagnostics.png',dpi=160);plt.close(fig)
    result=dict(scope=__doc__,episodes=summaries,new_samples=parent.get('completed_samples'),ppo_updates=len(parent['updates']))
    (a.directory/'episode_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
