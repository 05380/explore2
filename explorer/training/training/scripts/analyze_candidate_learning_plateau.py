#!/usr/bin/env python3
"""Diagnose repeated measured-no-progress behavior; no policy or map mutation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def analyze(root,rule=None,plot=False):
    names=['initial_nominal','pilot_nominal','final_nominal','initial_heldout','final_heldout']
    reports={name:json.loads((root/'evaluations'/name/'report.json').read_text()) for name in names}
    cases={}
    for name,r in reports.items():
        ts=r['transitions'];goals=r['goals']
        repeated=Counter((tuple(g['pose']['position_m']),round(g['pose']['yaw_rad'],6),g['status']) for g in goals)
        cases[name]=dict(last_120_seconds_new_voxels=sum(t['new_sensor_voxels'] for t in ts[-120:]),
            last_120_seconds_new_connected_cells=sum(t['first_certified_cells_this_step'] for t in ts[-120:]),
            goal_outcomes=dict(Counter(g['status'] for g in goals)),
            most_repeated_views=[dict(position_m=p,yaw_rad=y,status=s,count=count) for (p,y,s),count in repeated.most_common(4)])
    training=[];depth_frames=0;checks={}
    for stage in ['pilot_train','progress_train']:
        audit=json.loads((root/stage/'parallel_audit.json').read_text());checks[stage+'_full_audit']=audit['passed'] and audit['sensor_audits_included']
        for w in (0,1):
            p=root/stage/f'worker_{w}'
            a=json.loads((p/'curriculum_progress_audit.json').read_text())
            training.extend(dict(stage=stage,worker=w,**e) for e in a['episodes'])
            d=json.loads((p/'depth_evidence_audit.json').read_text());depth_frames+=d['frames'];checks[f'{stage}_{w}_camera_audit']=d['passed'] and d['calibration_contract']=='fx_fy_cx_cy_pixel_centers_v2'
    for name in names:
        p=root/'evaluations'/name;d=json.loads((p/'depth_evidence_audit.json').read_text());depth_frames+=d['frames']
        checks[name+'_evaluation_audit']=json.loads((p/'evaluation_gate.json').read_text())['passed']
    full=[e for e in training if e['decisions']==360]
    result=dict(passed=all(checks.values()),checks=checks,full_training_episodes=len(full),all_episode_segments=len(training),
        training_episodes_with_outside_flight=sum(e['longest_outside_launch_s']>0 for e in full),
        training_and_eval_depth_frames=depth_frames,cases=cases,
        interpretation='Repeated zero novelty and zero new safe cells are observed. One seed and no successful training departures do not prove PPO incapable or converged.')
    (root/'learning_plateau_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        selected={'Initial network':reports['initial_nominal'],'PPO +4096':reports['final_nominal']}
        if rule:selected['Rule feasibility']=json.loads((rule/'report.json').read_text())
        fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        colors=['#707d89','#bc553f','#187b70']
        for (name,r),color in zip(selected.items(),colors):
            ts=r['transitions'];time=np.cumsum([t['elapsed_s'] for t in ts])
            axes[0].plot(time,np.cumsum([t['first_certified_cells_this_step'] for t in ts]),label=name,color=color)
            axes[1].plot(time,np.cumsum([t['new_sensor_voxels'] for t in ts]),label=name,color=color)
            physical=[s for row in r['trace'] for s in row['substeps']][::12]
            axes[2].plot([s['time_s']-r['episodes'][0]['start_time_s'] for s in physical],[s['position_m'][0] for s in physical],label=name,color=color)
        for ax in axes:ax.set_xlabel('Simulated time (s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0].set_ylabel('First certified connected cells');axes[1].set_ylabel('New measured voxels');axes[2].set_ylabel('Actual x (m)')
        axes[2].axhline(2.5,color='#777777',linestyle='--',linewidth=.8);axes[2].axhline(4.,color='#777777',linestyle=':',linewidth=.8)
        fig.suptitle('360 s short corridor | fixed camera 0.2-5 m | 1 m obstacle outer gap\nSingle-seed evaluation; rule feasibility is not learned performance',fontsize=11)
        fig.savefig(root/'learning_plateau.png',dpi=160);plt.close(fig)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--rule',type=Path);p.add_argument('--plot',action='store_true');a=p.parse_args()
    print(json.dumps(analyze(a.root,a.rule,a.plot),indent=2))
