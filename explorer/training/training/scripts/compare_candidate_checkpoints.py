#!/usr/bin/env python3
"""Compare audited, fixed-condition Isaac checkpoint evaluations; no policy updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def collect(directory):
    paths={name:directory/name for name in ('report.json','evaluation_gate.json','curriculum_progress_audit.json','comparison_summary.json')}
    data={name:json.loads(path.read_text()) for name,path in paths.items()}
    report=data['report.json'];gate=data['evaluation_gate.json'];progress=data['curriculum_progress_audit.json']
    assert report['passed'] and all(report['checks'].values()), 'native integrity/safety failure'
    assert gate['passed'] and all(gate['checks'].values()), 'evaluation audit failure'
    assert progress['passed'] and not progress['failures'], 'physical entry audit failure'
    assert report['checks']['no_parameter_changes'] and gate['summary']['loaded_eval_actions_exact']
    assert gate['checkpoint_sha256']==report['comparison_checkpoint']['sha256'], 'checkpoint identity mismatch'
    episodes=[ep for ep in progress['episodes'] if ep['phase']=='eval'];assert len(episodes)==1
    ep=episodes[0];summary=dict(gate['summary'])
    assert summary['eval_steps']==report['task_config']['comparison']['steps']==ep['decisions']
    masks=np.array([d['action_mask'] for d in report['decisions']],dtype=bool)
    summary.update(wait_actions=sum(t['requested']=='WAIT' for t in report['transitions']),
        forced_wait_steps=int(((masks.sum(1)==1)&masks[:,-1]).sum()),
        target_choice_opportunities=int((masks[:,:-2].sum(1)>1).sum()),
        audited_unique_new_cell_arrivals=ep['unique_new_cells_at_completed_goals'],
        audited_new_cell_completions=ep['verified_new_cell_goals_completed'],
        first_open_elapsed_s=ep['first_open_elapsed_s'])
    return report,summary,{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}


def plot(reports,summaries,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    information_top=max(sum(t['new_sensor_voxels'] for t in r['transitions']) for r in reports.values())*1.08
    connected_top=max(max(t['reachability']['episode_new_connected_cells'] for t in r['transitions']) for r in reports.values())*1.08
    fig,axes=plt.subplots(2,len(reports),figsize=(6*len(reports),8),squeeze=False,layout='constrained')
    for col,(label,r) in enumerate(reports.items()):
        s=summaries[label];ax=axes[0,col];mc=r['task_config']['map'];lo=np.array(mc['surveyed_launch_min_m']);hi=np.array(mc['surveyed_launch_max_m'])
        ax.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],fill=False,linestyle='--',edgecolor='gray'))
        # Offline visualization only: scene geometry never enters actor/reward.
        xy=[]
        for obstacle in r['config']['scene']['obstacles']:
            center=np.array(obstacle['position_m']);size=np.array(obstacle['size_m'])
            if size[2]<1:continue  # Do not obscure the plan view with the ceiling.
            ax.add_patch(Rectangle((center-size/2)[:2],*size[:2],facecolor='#cccccc',edgecolor='#777777'))
            xy.extend([(center-size/2)[:2],(center+size/2)[:2]])
        rows=r['trace'];points=np.array([row['position_m'] for row in rows]);xy.extend(points[:,:2])
        ax.plot(points[:,0],points[:,1],color='#176B96',linewidth=1.5)
        ax.plot(*r['episodes'][0]['initial_position_m'][:2],'k+',markersize=9)
        ax.plot(*points[-1,:2],'o',color='#C65D21',markersize=5)
        for goal in r['goals']:
            p=goal['pose'];yaw=p['yaw_rad'];color='#3B8D5A' if goal['completed'] else '#999999'
            ax.arrow(p['position_m'][0],p['position_m'][1],.3*np.cos(yaw),.3*np.sin(yaw),width=.012,head_width=.12,color=color,alpha=.7,length_includes_head=True)
        xy=np.array(xy);ax.set(xlim=(xy[:,0].min()-.5,xy[:,0].max()+.5),ylim=(xy[:,1].min()-.5,xy[:,1].max()+.5),
            xlabel='X (m)',ylabel='Y (m)',title=f'{label}: {s["checkpoint_train_steps"]} training steps\ncompleted views={s["completed_goals"]}, new-cell arrivals={s["audited_unique_new_cell_arrivals"]}')
        ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.legend(handles=[Line2D([0],[0],color='#176B96',label='Actual flight'),Line2D([0],[0],color='gray',linestyle='--',label='Surveyed launch'),Line2D([0],[0],color='#3B8D5A',marker='>',linestyle='',label='Completed view heading')],fontsize=8,loc='lower left')
        ax=axes[1,col];ts=r['transitions'];start=r['episodes'][0]['start_time_s'];time=np.array([t['end_time_s']-start for t in ts])
        ax.plot(time,np.cumsum([t['new_sensor_voxels'] for t in ts]),label='All new sensed voxels',color='#176B96')
        ax.plot(time,np.cumsum([t['assigned_new_sensor_voxels'] for t in ts]),label='Assigned-region voxels',color='#D38931')
        ax.set(xlabel='Simulation time (s)',ylabel='New sensed voxels',ylim=(0,max(1.,information_top)));ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8)
        right=ax.twinx();right.step(time,[t['reachability']['episode_new_connected_cells'] for t in ts],where='post',color='#398851',linestyle='--',label='New connected safe cells')
        right.set_ylim(0,max(1.,connected_top));right.set_ylabel('New connected safe cells',color='#398851');right.legend(loc='lower right',fontsize=8)
    fig.suptitle('Fixed 96 s room evaluation | Same sensor and safety constraints | Single seed, not mission completion')
    fig.savefig(output,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',action='append',required=True,metavar='LABEL=DIR');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    reports={};summaries={};sources={};reference=None;initial_digest=None
    for value in args.case:
        label,path=value.split('=',1)
        if label in reports:raise ValueError('duplicate case label')
        directory=Path(path);report,summary,hashes=collect(directory)
        conditions={k:report[k] for k in ('config','vehicle','task_config')}
        digest=report['comparison_summary']['initial_observation_sha256']
        if reference is not None:assert conditions==reference and digest==initial_digest,'evaluation conditions differ'
        else:reference=conditions;initial_digest=digest
        reports[label]=report;summaries[label]=summary;sources[label]=dict(directory=str(directory.resolve()),sha256=hashes)
    if len(reports)<2:raise ValueError('at least two matched evaluations required')
    baseline=next(iter(summaries));a=summaries[baseline]
    metrics=('new_sensor_voxels','assigned_new_sensor_voxels','first_certified_connected_cells','audited_unique_new_cell_arrivals',
        'audited_new_cell_completions','completed_goals','return_sum','wait_actions','forced_wait_steps','path_length_m','max_excursion_m')
    output=dict(scope=__doc__,matched_conditions=True,baseline=baseline,cases=summaries,
        deltas_from_baseline={label:{k:s[k]-a[k] for k in metrics} for label,s in summaries.items() if label!=baseline},
        sources=sources,analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        single_seed=True,heldout_evaluated=False,convergence_proven=False,forest_or_swarm_success_proven=False)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'checkpoint_comparison.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    plot(reports,summaries,args.output/'checkpoint_comparison.png')
    print(json.dumps({k:output[k] for k in ('matched_conditions','deltas_from_baseline')},indent=2))


if __name__=='__main__':main()
