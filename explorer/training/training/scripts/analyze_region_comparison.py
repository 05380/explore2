#!/usr/bin/env python3
"""Independent consistency audit and plots for real regional comparison logs."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np


def audit_arm(root,name):
    directory=root/name;r=json.loads((directory/'report.json').read_text())
    a=np.load(directory/'comparison_observations.npz',allow_pickle=False)
    ts=r['transitions'];ds=r['decisions'];ep=r['episodes'][0]
    shape=np.array(r['task_config']['region_tasks']['grid_shape'])
    block=np.array(r['task_config']['map']['shape'])//shape
    tasks=r['assignments'][0]['assignment']['task_ids']
    seen={tuple(i) for i in ep['ledger_initial_seen_indices']}
    counts={};unique=True;attribution=True
    for frame in r['frames']:
        if 'region_credit' not in frame:continue
        c=frame['region_credit'];indices=np.array(c['new_voxel_indices'],int).reshape(-1,3)
        keys={tuple(i) for i in indices}
        unique &= len(keys)==len(indices) and not bool(keys&seen);seen|=keys
        ids=np.ravel_multi_index((indices//block).T,tuple(shape)) if len(indices) else np.array([],int)
        assigned=int(np.isin(ids,tasks).sum())
        attribution &= assigned==c['assigned_new_sensor_voxels'] and len(indices)==frame['fusion']['new_sensor_voxels']
        counts[c['map_revision']]=(len(indices),assigned)
    rewards=True;fusion=True
    for t in ts:
        rows=[row for row in r['trace'] if t['start_time_s']<row['time_s']<=t['end_time_s']+1e-8]
        credits=[counts[row['fusion']['revision']] for row in rows if 'fusion' in row]
        total=sum(c[0] for c in credits);assigned=sum(c[1] for c in credits)
        fusion &= total==t['new_sensor_voxels'] and assigned==t['assigned_new_sensor_voxels']
        weights=r['task_config']['region_tasks']['reward']
        expected=(assigned*weights['assigned_weight']+total*weights['shared_weight'])/500
        expected-=.02*t['elapsed_s']+.02*t['path_length_m']+.1*t['switched']+.2*t['planner_failed']+.2*(t['safety_overrides']>0)+10*t['terminated']
        rewards &= math.isclose(expected,t['reward'],abs_tol=1e-8)
    physical=[s for row in r['trace'] for s in row['substeps']]
    pos=np.array([s['position_m'] for s in physical])
    initial=np.array(ep['initial_position_m']);extent=np.linalg.norm(pos-initial,axis=1)
    mc=r['task_config']['map'];lower=np.array(mc['surveyed_launch_min_m']);upper=np.array(mc['surveyed_launch_max_m'])
    streak=longest=0
    for outside in np.any((pos<lower)|(pos>upper),axis=1):
        streak=streak+1 if outside else 0;longest=max(longest,streak)
    summary=r['comparison_summary'];dt=r['config']['sim']['physics_dt']
    final=np.load(directory/'final_map.npz',allow_pickle=False)
    final_seen={tuple(i) for i in np.argwhere(final['sensor_seen']|final['trusted_launch'])}
    plan_ids={d['batch']['slots'][d['selected_index']]['candidate_id'] for d in ds if d['requested']=='POSE'}
    goal_plans=[p for p in r['plans'] if p['kind']=='GOAL']
    digest=hashlib.sha256()
    for key in sorted(k for k in a.files if k not in ('action','batch_id')):
        array=a[key][0];digest.update(key.encode());digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode());digest.update(array.tobytes())
    checks=dict(process_exit_zero=(root/(name+'.exit_code')).read_text().strip()=='0',
        native_shutdown_returned='ISAAC_NATIVE_SHUTDOWN_RETURNED' in (root/(name+'.log')).read_text(),
        native_integrity_and_safety=r['passed'],full_budget=len(ts)==r['task_config']['comparison']['steps'],
        recorded_actions_match=np.array_equal(a['action'],[t['action'] for t in ts]),
        frozen_batches_match=np.array_equal(a['batch_id'],[t['batch_id'] for t in ts]),
        frozen_masks_match=np.array_equal(a['action_mask'],[d['action_mask'] for d in ds]),
        selected_actions_valid=all(a['action_mask'][i,int(x)] for i,x in enumerate(a['action'])),
        no_padding_actions=not np.any(a['action_mask'][:,:64]&~a['present']),
        initial_observation_hash=digest.hexdigest()==summary['initial_observation_sha256'],
        source_snapshot_matches=all(hashlib.sha256((root/'source_snapshot'/p).read_bytes()).hexdigest()==sha for p,sha in r['source_sha256'].items()),
        fixed_task_context=all(np.array_equal(x,np.isin(np.arange(int(np.prod(shape))),tasks).reshape(tuple(shape))) for x in a['task_map'][:,0]),
        unique_credit=unique,regional_attribution=attribution,transition_frame_counts=fusion,
        independent_reward=rewards,final_seen_matches_ledger=seen==final_seen,
        raw_excursion_matches=math.isclose(float(extent.max()),summary['max_excursion_m'],abs_tol=1e-7),
        raw_outside_time_matches=math.isclose(longest*dt,summary['longest_outside_launch_s'],abs_tol=1e-7),
        planned_only_selected_goals=all(p['candidate_id'] in plan_ids for p in goal_plans),
        certified_installed_goals=all(any(p['trajectory'] is not None and p['trajectory']['trajectory_id']==g['trajectory_id']
            and p['certificate']['passed'] and np.allclose(p['trajectory']['position_controls'][-1],g['pose']['position_m'],atol=1e-6,rtol=0)
            for p in goal_plans) for g in r['goals']),
        no_completion_claim=not summary['region_completion_verified'] and not summary['swarm_verified'])
    result=dict(passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},summary=summary,
        metrics=r['metrics'],initial_frame_excluded=ep['initial_sensor_novelty_excluded'])
    (directory/'independent_audit.json').write_text(json.dumps(result,indent=2))
    return r,result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    root=args.directory;reports={};audits={}
    for name in ('rule','untrained','ppo'):reports[name],audits[name]=audit_arm(root,name)
    ref=reports['rule'];initial=np.load(root/'rule/initial_map.npz',allow_pickle=False)
    hashes=[r['comparison_summary']['initial_observation_sha256'] for r in reports.values()]
    config_equal=all(r['task_config']==ref['task_config'] and r['vehicle']==ref['vehicle'] and r['config']==ref['config'] for r in reports.values())
    initial_equal=True
    for name in ('untrained','ppo'):
        other=np.load(root/name/'initial_map.npz',allow_pickle=False)
        initial_equal &= all(np.array_equal(initial[k],other[k],equal_nan=True) for k in ('state','sensor_seen','trusted_launch','position','orientation_wxyz'))
    checks=dict(all_arm_audits=all(a['passed'] for a in audits.values()),identical_configs=config_equal,
        identical_initial_map_and_pose=initial_equal,identical_initial_policy_inputs=len(set(hashes))==1)
    summary=dict(schema='region_comparison_audit_v1',passed=bool(all(checks.values())),
        checks={k:bool(v) for k,v in checks.items()},arms=audits,
        scope='one east task, one scene, one seed; existing PPO trained only 32 decisions; no convergence or region-completion claim',
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'comparison_audit.json').write_text(json.dumps(summary,indent=2))
    columns=['policy','checkpoint_train_steps','decisions','max_excursion_m','longest_outside_launch_s','entered_task',
        'assigned_new_sensor_voxels','new_sensor_voxels','completed_goals','planner_rejections','safety_overrides',
        'max_candidate_excursion_m','max_reachable_excursion_m','outside_candidate_decisions','outward_gate','wall_s']
    with (root/'comparison_table.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        writer.writerows(a['summary'] for a in audits.values())
    figures=root/'figures';figures.mkdir(exist_ok=True)
    (figures/'data-manifest.md').write_text(
        '# Real native diagnostic data\n\n| Figure | Data | Type | Script | Outputs |\n|---|---|---|---|---|\n'
        '| regional_comparison | ../{rule,untrained,ppo}/report.json; ../comparison_table.csv | Real Isaac logs | training/scripts/analyze_region_comparison.py | regional_comparison.png / .svg |\n\n'
        'One scene and seed. Fixture outlines are evaluation context, never policy input. New voxel counts exclude initial observations; they are not task completion percentages.\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    colors=['#4E79A7','#F28E2B','#59A14F'];labels=['Rule','Untrained network','PPO (32 training steps)']
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    ax=axes[0,0];region=ref['task_config']['region_tasks']['regions']['east']
    ax.add_patch(Rectangle(region['lower'][:2],region['upper'][0]-region['lower'][0],region['upper'][1]-region['lower'][1],
        facecolor='#4E79A7',alpha=.1,label='East task'))
    lo=np.array(ref['task_config']['map']['surveyed_launch_min_m']);hi=np.array(ref['task_config']['map']['surveyed_launch_max_m'])
    ax.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],fill=False,linestyle='--',edgecolor='#555555',label='Launch prior'))
    for obstacle in ref['config']['scene']['obstacles']:
        xy=np.array(obstacle['position_m'][:2]);size=np.array(obstacle['size_m'][:2])
        ax.add_patch(Rectangle(xy-size/2,*size,facecolor='#999999',alpha=.25))
    for (name,r),color,label in zip(reports.items(),colors,labels):
        trace=r['trace'];start=r['episodes'][0]['start_time_s']
        pts=np.array([row['position_m'] for row in trace]);times=np.array([row['time_s']-start for row in trace])
        initial=np.array(r['episodes'][0]['initial_position_m'])
        axes[0,0].plot(pts[:,0],pts[:,1],color=color,label=label,lw=1.5)
        axes[0,1].plot(times,np.linalg.norm(pts-initial,axis=1),color=color,label=label)
        ts=r['transitions'];t=np.array([row['end_time_s']-start for row in ts])
        axes[1,0].plot(t,np.cumsum([row['assigned_new_sensor_voxels'] for row in ts]),color=color,label=label)
        reach=np.array([row['diagnostic']['reachable_max_excursion_m'] for row in r['comparison_records']])
        # No whole-voxel-safe start cell can occur during certified continuous motion.
        # Show these graph-query failures as gaps, not loss of all physical free space.
        reach[reach==0]=np.nan
        axes[1,1].plot(t,reach,color=color,label=label)
    axes[0,0].set(xlim=(-6,12),ylim=(-7,10),xlabel='World X (m)',ylabel='World Y (m)',title='Actual flight; grey = fixture bounds')
    axes[0,0].set_aspect('equal');axes[0,0].legend(fontsize=7)
    axes[0,1].axhline(5,color='#555555',ls='--',lw=.8)
    axes[0,1].set(xlabel='Simulation time (s)',ylabel='Distance from start (m)',title='Actual excursion')
    axes[1,0].set(xlabel='Simulation time (s)',ylabel='New task voxels (count)',title='Measured regional information')
    axes[1,1].set(xlabel='Simulation time (s)',ylabel='Connected safe extent from start (m)',title='Voxel graph extent (gaps: start cell uncertified)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Matched 90 s diagnostic | fixed east task | one scene and seed',fontsize=12)
    fig.savefig(figures/'regional_comparison.png',dpi=450);fig.savefig(figures/'regional_comparison.svg');plt.close(fig)
    print(json.dumps(dict(passed=summary['passed'],checks=summary['checks'],arms={n:a['summary'] for n,a in audits.items()}),indent=2))
    return 0 if summary['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
