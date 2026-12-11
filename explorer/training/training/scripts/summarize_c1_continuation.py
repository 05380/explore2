#!/usr/bin/env python3
"""Audit-linked C1a continuation summary, with paired action seeds and no promotion claim."""
import argparse,hashlib,json,statistics
from pathlib import Path


def behavior(report):
    """Post-hoc descriptive counts; never fed into the policy or rewards."""
    decisions=report['decisions'];transitions=report['transitions']
    if len(decisions)!=len(transitions):
        raise ValueError('decision/transition count mismatch')
    choice=translation=hold=0
    for decision,transition in zip(decisions,transitions):
        action=decision['selected_index']
        if action!=transition['action'] or not decision['action_mask'][action]:
            raise ValueError('decision/transition action mismatch')
        choice+=sum(decision['action_mask'][:-2])>1
        if action<len(decision['batch']['slots']):
            pose=decision['batch']['slots'][action]
            translation+=pose['path_length_m']>1e-6
            hold+=pose['path_length_m']<=1e-6
    components={key:sum(t['reward_components'].get(key,0.) for t in transitions)
                for key in sorted({k for t in transitions for k in t['reward_components']})}
    reward_sum=sum(t['reward'] for t in transitions)
    if abs(sum(components.values())-reward_sum)>1e-7:
        raise ValueError('reward components do not reproduce return')
    durations=[g['end_time_s']-g['start_time_s'] for g in report['goals'] if g['completed'] and 'end_time_s' in g]
    feedback=report['execution_feedback']
    return dict(steps=len(transitions),target_choice_opportunities=choice,
        completed_goal_duration_median_s=statistics.median(durations) if durations else None,
        measured_feedback_results=len(feedback),
        feedback_with_zero_new_voxels=sum(f['new_sensor_voxels']==0 for f in feedback),
        final_24_steps_new_voxels=sum(t['new_sensor_voxels'] for t in transitions[-24:]),
        selected_translation_poses=translation,selected_hold_poses=hold,
        continue_steps=sum(t['requested']=='CONTINUE' for t in transitions),
        wait_steps=sum(t['requested']=='WAIT' for t in transitions),
        positive_novelty_steps=sum(t['new_sensor_voxels']>0 for t in transitions),
        positive_connected_signal_steps=sum(t['first_certified_cells_this_step']>0 for t in transitions),
        reward_components=components,return_sum=reward_sum)


def summarize(root):
    read=lambda p:json.loads(p.read_text())
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=read(root/'protocol.json');parent=Path(protocol['parent']);checks={};segments=[];evidence=[]
    previous=root/'input_policy.pt';expected_initial=protocol['initial_steps'];training_episodes=[]
    for cumulative in protocol['segments']:
        directory=root/f'train_{cumulative}';training=read(directory/'summary.json');audit=read(directory/'parallel_audit.json');boundary=read(directory/'resume_boundary_audit.json')
        checks[f'{cumulative}:native_full_audit']=training['passed'] and audit['passed'] and audit['sensor_audits_included'] and not audit['partial']
        checks[f'{cumulative}:resume_boundary']=boundary['passed'] and training['resume']['checkpoint_sha256']==digest(previous) and not training['resume']['execution_changes']
        checks[f'{cumulative}:step_count']=training['initial_train_steps']==expected_initial and training['completed_steps']==protocol['segment_steps'] and training['cumulative_train_steps']==cumulative
        checks[f'{cumulative}:no_teacher']='rule_guidance' not in training['settings']
        episodes=[e for i in range(2) for e in read(directory/f'worker_{i}'/'curriculum_progress_audit.json')['episodes']]
        training_episodes.extend(episodes)
        segments.append(dict(cumulative_steps=cumulative,episodes=len(episodes),
            episodes_with_new_cells=sum(e['first_certified_connected_cells']>0 for e in episodes),
            episodes_with_verified_new_cell_observation=sum(e['unique_new_cells_at_completed_goals']>0 for e in episodes),
            totals=training['totals'],wall_s=training['wall_s_including_start_stop'],audit_checks=len(audit['checks']),
            decision_diagnostics=audit['decision_diagnostics'],
            behavior_by_worker=[behavior(read(directory/f'worker_{i}'/'report.json')) for i in range(2)]))
        previous=directory/'candidate_policy.pt';expected_initial=cumulative
        evidence.extend([directory/'parallel_audit.json',directory/'resume_boundary_audit.json'])
    paths={'baseline_greedy':parent/'after_greedy','baseline_shift':parent/'after_shift','baseline_sampled_7':parent/'after_sampled'}
    paths.update({f'baseline_sampled_{s}':root/f'baseline_768_sampled_{s}' for s in (11,19)})
    paths.update({f'greedy_{step}':root/f'eval_{step}_greedy' for step in protocol['segments']})
    paths.update({f'final_sampled_{s}':root/f'eval_3840_sampled_{s}' for s in protocol['sampling_seeds']})
    paths['final_shift']=root/'eval_3840_shift'
    gates={n:read(p/'evaluation_gate.json') for n,p in paths.items()};reports={n:read(p/'report.json') for n,p in paths.items()}
    for name,path in paths.items():
        gate=gates[name];report=reports[name];checks[name+':audit']=gate['passed'] and gate['report_sha256']==digest(path/'report.json')
        checks[name+':full_budget']=gate['summary']['eval_steps']==96 and abs(sum(t['elapsed_s'] for t in report['transitions'])-96)<1e-4
        evidence.append(path/'evaluation_gate.json')
    pairs=[('baseline_greedy',f'greedy_{step}') for step in protocol['segments']]
    pairs += [(f'baseline_sampled_{s}',f'final_sampled_{s}') for s in protocol['sampling_seeds']]+[('baseline_shift','final_shift')]
    changes={}
    for before,after in pairs:
        a,b=reports[before],reports[after];ga,gb=gates[before],gates[after]
        checks[after+':same_task']=a['task_config']==b['task_config']
        checks[after+':same_sensor_physics_vehicle']=a['config']==b['config'] and a['vehicle']==b['vehicle']
        checks[after+':same_initial_observation']=ga['initial_observation_sha256']==gb['initial_observation_sha256']
        code=lambda report:{k:v for k,v in report['source_sha256'].items() if k.endswith('.py')}
        checks[after+':same_runtime_code']=code(a)==code(b)
        changes[after]={k:gb['summary'][k]-ga['summary'][k] for k in ['new_sensor_voxels','return_sum','first_certified_connected_cells','distinct_new_cells_with_completed_observation']}
    baseline_hash=digest(root/'input_policy.pt');final_hash=digest(previous)
    for name,r in reports.items():
        expected=baseline_hash if name.startswith('baseline_') else (digest(root/f'train_{name.split("_")[-1]}/candidate_policy.pt') if name.startswith('greedy_') else final_hash)
        checks[name+':checkpoint_exact']=r['comparison_checkpoint']['sha256']==expected
    fields=['new_sensor_voxels','return_sum','completed_goals','first_certified_connected_cells','distinct_new_cells_with_completed_observation','max_excursion_m','run_minimum_outer_gap_m','planner_failures','safety_overrides','terminated']
    cases={n:{k:g['summary'][k] for k in fields} for n,g in gates.items()}
    case_behavior={n:behavior(report) for n,report in reports.items()}
    driver=read(root/'driver_status.json');checks['driver_finished']=driver['status']=='complete' and all(s['exit_code']==0 for s in driver['stages'])
    result=dict(passed=all(checks.values()),checks=checks,segments=segments,cases=cases,case_behavior=case_behavior,paired_changes=changes,
        added_steps=sum(s['totals'].get('environment_steps',protocol['segment_steps']) for s in segments),
        target_choice_opportunities=sum(s['totals']['target_choice_opportunities'] for s in segments),
        training_episodes=len(training_episodes),training_episodes_with_new_cell_observation=sum(e['unique_new_cells_at_completed_goals']>0 for e in training_episodes),
        final_sampled_runs_with_new_cell_observation=sum(cases[f'final_sampled_{s}']['distinct_new_cells_with_completed_observation']>0 for s in protocol['sampling_seeds']),
        evidence=[dict(path=str(p),sha256=digest(p)) for p in evidence],
        scope='One continued training seed and one room; three paired sampling seeds and one existing heldout initial position. Integrity checks do not establish curriculum mastery.',
        curriculum_mastered=False,area_completion_proven=False,swarm_proven=False)
    (root/'continuation_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def plot_summary(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=result['cases'];steps=[768]+[s['cumulative_steps'] for s in result['segments']]
    greedy=[cases['baseline_greedy']]+[cases[f'greedy_{step}'] for step in steps[1:]]
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    axes[0,0].plot(steps,[c['new_sensor_voxels'] for c in greedy],'o-',color='#216778')
    axes[0,0].set(xlabel='C1 training environment steps',ylabel='New measured voxels',title='Matched 96 s greedy evaluations')
    axes[0,1].plot(steps,[c['first_certified_connected_cells'] for c in greedy],'o-',label='New safe connected cells',color='#216778')
    axes[0,1].plot(steps,[c['distinct_new_cells_with_completed_observation'] for c in greedy],'s--',label='New cells reached and observed',color='#c47843')
    axes[0,1].set(xlabel='C1 training environment steps',ylabel='Cell count',title='Measured spatial progress');axes[0,1].legend(fontsize=8)
    seeds=[7,11,19]
    for i,seed in enumerate(seeds):
        before=cases[f'baseline_sampled_{seed}']['distinct_new_cells_with_completed_observation']
        after=cases[f'final_sampled_{seed}']['distinct_new_cells_with_completed_observation']
        axes[1,0].plot([i-.18,i+.18],[before,after],color='#aab3ba',zorder=1)
        axes[1,0].scatter(i-.18,before,color='#858e99',label='768-step model' if i==0 else None,zorder=2)
        axes[1,0].scatter(i+.18,after,color='#216778',label='3840-step model' if i==0 else None,zorder=2)
    axes[1,0].set(xticks=range(3),xticklabels=[str(s) for s in seeds],xlabel='Paired action sampling seed',ylabel='New cells reached and observed',title='Same task and initial observation');axes[1,0].legend(fontsize=8)
    segments=result['segments'];counts=[s['episodes_with_verified_new_cell_observation'] for s in segments]
    axes[1,1].bar([str(s['cumulative_steps']) for s in segments],counts,color='#216778')
    for i,(count,segment) in enumerate(zip(counts,segments)):
        axes[1,1].text(i,count+.15,f"{count}/{segment['episodes']}",ha='center',fontsize=9)
    axes[1,1].set(xlabel='End of training segment',ylabel='Episodes reaching and observing new cells',title='Training experience (not independent evaluation)',ylim=(0,9))
    for ax in axes.flat:ax.grid(axis='y',alpha=.18)
    for ax in (axes[0,1],axes[1,0]):
        ax.set_ylim(bottom=-.3)
    fig.suptitle('Isaac Sim C1a | fixed room and reward | 2 single-drone training worlds\nOne training seed; no full-area or multi-drone success claim',fontsize=11)
    fig.savefig(root/'continuation_comparison.png',dpi=160);plt.close(fig)

    from matplotlib.patches import Rectangle
    protocol=json.loads((root/'protocol.json').read_text())
    paths=[Path(protocol['parent'])/'after_greedy',root/'eval_3072_greedy',root/'eval_3840_greedy']
    labels=['768-step baseline','3072-step checkpoint','3840-step final checkpoint']
    fig,axes=plt.subplots(1,3,figsize=(12,5.1))
    fig.subplots_adjust(left=.055,right=.985,bottom=.12,top=.78,wspace=.25)
    for ax,directory,label in zip(axes,paths,labels):
        report=json.loads((directory/'report.json').read_text())
        points=[s['position_m'] for t in report['trace'] for s in t['substeps']][::6]
        summary=json.loads((directory/'evaluation_gate.json').read_text())['summary']
        ax.add_patch(Rectangle((-4.1,-4.1),8.2,8.2,facecolor='#d5d9dd',edgecolor='#808a92'))
        ax.add_patch(Rectangle((-3.9,-3.9),7.8,7.8,facecolor='white',edgecolor='none'))
        ax.add_patch(Rectangle((-2.5,-2.5),5,5,fill=False,linestyle='--',edgecolor='#a4a9af',label='Initial surveyed XY box'))
        ax.plot([p[0] for p in points],[p[1] for p in points],color='#216778',linewidth=1.5,label='Measured flight path')
        start=report['episodes'][0]['initial_position_m'];ax.scatter(start[0],start[1],marker='*',s=80,color='#c47843',label='Start',zorder=4)
        ax.set(xlim=(-4.3,4.3),ylim=(-4.3,4.3),xlabel='World x (m)',ylabel='World y (m)',aspect='equal',
            title=label+f"\nNew safe cells: {summary['first_certified_connected_cells']}; reached/observed: {summary['distinct_new_cells_with_completed_observation']}")
        ax.title.set_fontsize(10)
        ax.grid(alpha=.12)
    axes[0].legend(loc='lower left',fontsize=7)
    fig.suptitle('Actual 96 s greedy flight paths in the same C1a room\nNew safe cells can be inside the initial surveyed box; this is not outward-area completion',fontsize=10)
    fig.savefig(root/'continuation_paths.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--plot',action='store_true');args=p.parse_args();result=summarize(args.root)
    if args.plot and result['passed']:plot_summary(args.root,result)
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 2)
