#!/usr/bin/env python3
"""Report audited epoch trials; censored training episodes are not success rates.

Partial output explicitly lists missing arms/evaluations. Does not select a
winner, alter a policy, or start simulation/training. Plot only new arm updates,
so the residual-candidate interface change is not hidden in a history curve.
"""
import argparse,csv,hashlib,json,os,time
from collections import Counter
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        keys=sorted({k for r in rows for k in r});w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def episode_kind(episode):
    if episode.get('successful'):
        if not episode.get('terminated') or episode.get('truncated'):raise ValueError('invalid success flags')
        return 'success'
    if episode.get('terminated'):return 'failure'
    if episode.get('truncated'):
        reason=episode.get('truncation_reason','')
        if reason in ('PEER_EPISODE_RESET_BARRIER','PEER_CONTROL_BARRIER'):return 'peer_truncated'
        if reason:raise ValueError('unknown truncation reason')
        return 'horizon'
    return 'budget_partial'


def summarize(root,geometry_review=None):
    queue=root if geometry_review is None else geometry_review
    state=json.loads((queue/'status.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    out=queue/'results_review';out.mkdir(exist_ok=True);sources={};updates=[];arms=[];episodes=[];evaluations=[]
    def read(path):
        raw=path.read_bytes();sources[str(path.resolve())]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    supplement=None
    if geometry_review is not None:
        revision=read(geometry_review/'protocol.json')
        if Path(revision['original_pilot']).resolve()!=root.resolve():raise ValueError('different original pilot')
        supplement=read(geometry_review/'clearance_recovery_audit.json')
        native=read(geometry_review/'native_geometry/report.json')
        if (not supplement['passed'] or not all(supplement['checks'].values()) or not native['passed']
                or supplement['native_geometry_sha256']!=sha(geometry_review/'native_geometry/report.json')):
            raise ValueError('verified supplementary clearance audit required')
    for epochs in (4,6):
        directory=root/f'epochs{epochs}/segment_000';audit_path=directory/'vector_ppo_audit.json'
        if not audit_path.exists():continue
        audit=read(audit_path);report=read(directory/'report.json');execution=read(directory/'execution.json')
        reviewed=None if supplement is None else next((r for r in supplement['arms'] if r['epochs']==epochs),None)
        if reviewed is not None and (reviewed['report_sha256']!=sha(directory/'report.json')
                or reviewed['original_audit_sha256']!=sha(audit_path) or reviewed['checkpoint_sha256']!=sha(directory/'checkpoint_4.pt')):
            raise ValueError('stale supplementary arm evidence')
        if audit['report_sha256']!=sha(directory/'report.json') or (reviewed is None and (not audit['passed'] or not report['passed'])):
            raise ValueError('audited training report required')
        if (execution['exit_code']!=(reviewed['original_exit_code'] if reviewed else 0)
                or not execution['native_shutdown_returned'] or audit['total_samples']!=3072):
            raise ValueError('fully completed native arm required')
        counts=Counter();minimum=float('inf');peer_lost=0.;collected=0
        for world in range(4):
            r=read(directory/f'env_{world}/report.json');minimum=min(minimum,r['metrics']['min_actual_surface_gap_lower_bound_m'])
            if reviewed is not None and reviewed['worlds'][world]['report_sha256']!=sha(directory/f'env_{world}/report.json'):
                raise ValueError('stale world clearance evidence')
            for episode in r['episodes']:
                ts=[t for t in r['transitions'] if t['episode_id']==episode['episode_id']];kind=episode_kind(episode)
                duration=sum(t['elapsed_s'] for t in ts);counts[kind]+=1;collected+=len(ts)
                if kind=='peer_truncated':peer_lost+=max(0.,120.-duration)
                episodes.append(dict(epochs=epochs,world=world,episode_id=episode['episode_id'],kind=kind,
                    decisions=len(ts),duration_s=duration,return_sum=sum(t['reward'] for t in ts),
                    final_task_fraction=ts[-1]['task_completion']['observed_classified_fraction']))
        if collected!=3072:raise ValueError('world sample count differs from audit')
        progress=[json.loads(line) for line in (directory/'training_progress.jsonl').read_text().splitlines()]
        if [p['completed_samples'] for p in progress]!=[768,1536,2304,3072]:raise ValueError('four saved update records required')
        for p in progress:
            u=p['latest_update'];updates.append(dict(epochs=epochs,new_samples=p['completed_samples'],
                parent_steps=p['initial_train_steps'],mean_reward=p['mean_reward'],information=p['mean_assigned_new_sensor_voxels'],
                choice_samples=u['pose_choice_samples'],choice_kl=u['exact_choice_kl_after'],
                choice_entropy_before=u['choice_entropy_before'],choice_entropy_after=u['choice_entropy_after'],
                overall_entropy=u['entropy'],policy_loss=u['policy_loss'],value_loss=u['value_loss'],actor_head_delta=u['actor_head_delta_l2']))
        total_choices=sum(p['latest_update']['pose_choice_samples'] for p in progress)
        arms.append(dict(epochs=epochs,new_samples=3072,branch_steps=23040,updates=4,episode_counts=dict(counts),
            original_runtime_passed=report['passed'],clearance_supplement_used=reviewed is not None,
            multi_pose_samples=total_choices,multi_pose_fraction=total_choices/3072,
            peer_truncated_unused_episode_seconds=peer_lost,minimum_outer_gap_m=minimum if reviewed is None else min(w['primitive_min_m'] for w in reviewed['worlds']),
            collection_wall_s=sum(p['latest_update']['collection_wall_s'] for p in progress),
            optimizer_wall_s=sum(p['latest_update']['ppo_update_wall_s'] for p in progress)))
    layout=Path(protocol['layout_review']);parent_rows=read(layout/'comparison.json')['results']
    chosen=[('parent_19968',Path(r['directory']),r) for r in parent_rows if r['case'].endswith('_residual')]
    chosen +=[(r['case'].split('_')[0],Path(r.get('directory',root/r['case'])),r) for r in state.get('evaluation_results',[])]
    for label,directory,row in chosen:
        report=read(directory/'report.json');gate=read(directory/'evaluation_gate.json')
        if row['report_sha256']!=sha(directory/'report.json') or gate['report_sha256']!=row['report_sha256']:
            raise ValueError('stale fixed evaluation')
        if not gate['passed'] and not (row.get('evidence_valid') and row.get('reviewed_planning_failure')):
            raise ValueError('unreviewed evaluation failure')
        completion=report['task_completion_checks'][-1];summary=report['comparison_summary']
        seed=int(next(x[4:] for x in row['case'].split('_') if x.startswith('seed')))
        evaluations.append(dict(arm=label,layout_seed=seed,complete=completion['complete'],
            directory=str(directory),
            physical_and_runtime_gate_passed=gate['passed'],failure=report['transitions'][-1]['failure'],
            classified_cells=completion['observed_classified_cells'],decisions=summary['decisions'],
            completion_seconds=completion['time_s']-report['episodes'][0]['start_time_s'] if completion['complete'] else None,
            first_task_entry_s=summary['first_task_entry_s'],return_sum=summary['return_sum'],path_m=summary['path_length_m'],
            initial_observation_sha256=summary['initial_observation_sha256']))
    comparison=read(queue/'comparison.json') if (queue/'comparison.json').exists() else None
    result=dict(scope=__doc__,queue_stage=state['stage'],queue_case=state.get('case'),arms=arms,
        missing_training_arms=[e for e in (4,6) if e not in {a['epochs'] for a in arms}],fixed_evaluations=evaluations,
        missing_fixed_evaluations=[f'epochs{e}_seed{s}' for e in (4,6) for s in (17,41,73) if not any(r['arm']==f'epochs{e}' and r['layout_seed']==s for r in evaluations)],
        final_first_batch_comparable=None if comparison is None else comparison['comparable'],
        automatically_selected_winner=None,production_promoted=False,
        limitation='One parent initialization, four updates per arm and three fixed layouts; descriptive pilot only. Training success counts include changing policies and censoring.',
        source_sha256=sources,reporter_sha256=sha(Path(__file__)))
    save(out/'review.json',result);write_csv(out/'updates.csv',updates);write_csv(out/'episodes.csv',episodes);write_csv(out/'fixed_evaluations.csv',evaluations)
    return result,updates,out


def plot(result,updates,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(11,10),layout='constrained')
    fields=[('mean_reward','Mean reward / sampled step'),('information','New task voxels / sampled step'),
            ('choice_kl','Exact KL on multi-pose choices'),('choice_entropy_after','Post-update entropy on multi-pose choices'),
            ('policy_loss','PPO policy loss'),('value_loss','Value loss')]
    for e,color in ((4,'#0077BB'),(6,'#EE7733')):
        rows=[r for r in updates if r['epochs']==e]
        if not rows:continue
        for ax,(field,label) in zip(axes.flat,fields):
            ax.plot([r['new_samples'] for r in rows],[r[field] for r in rows],marker='o',color=color,label=f'epochs={e}')
            ax.set(xlabel='New samples in this branch (parent: 19,968)',ylabel=label);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Epoch pilot | four updates per arm | native data and geometry reviewed')
    fig.savefig(out/'epoch_updates.png',dpi=180);fig.savefig(out/'epoch_updates.svg');plt.close(fig)


def plot_evaluations(result,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    colors={'parent_19968':'#228833','epochs4':'#0077BB','epochs6':'#EE7733'}
    for column,seed in enumerate((17,41,73)):
        rows=[r for r in result['fixed_evaluations'] if r['layout_seed']==seed]
        for index,row in enumerate(rows):
            report=json.loads((Path(row['directory'])/'report.json').read_text())
            start=report['episodes'][0]['start_time_s'];checks=report['task_completion_checks']
            color=colors[row['arm']];label=row['arm']+(' (complete)' if row['complete'] else ' (incomplete)')
            axes[0,column].plot([c['time_s']-start for c in checks],
                [c['task_cells']-c['observed_classified_cells'] for c in checks],color=color,label=label,lw=1.1)
            positions=[s['position_m'] for t in report['trace'] for s in t['substeps']]
            axes[1,column].plot([p[0] for p in positions],[p[1] for p in positions],color=color,lw=1.)
            axes[1,column].scatter(*positions[-1][:2],s=20,color=color,marker='x')
            if index==0:
                for ob in report['config']['scene']['obstacles']:
                    if ob['shape']=='sphere':axes[1,column].add_patch(Circle(ob['position_m'][:2],ob['size_m'][0]/2,color='grey',alpha=.2))
                region=report['task_config']['region_tasks']['regions']['east_patch']
                lo,hi=region['lower'],region['upper']
                axes[1,column].add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],facecolor='#BBCC33',alpha=.2,edgecolor='black'))
        axes[0,column].set(title=f'Layout {seed}',xlabel='Simulation seconds',ylabel='Unclassified task voxels (500 total)',xlim=(0,120))
        axes[0,column].set_yscale('symlog',linthresh=1);axes[0,column].set_ylim(0,500)
        axes[0,column].grid(alpha=.2);axes[0,column].legend(fontsize=8,loc='upper right')
        axes[1,column].scatter(0,0,marker='*',s=60,color='black')
        axes[1,column].set(xlabel='X (m)',ylabel='Y (m)',xlim=(-10,10),ylim=(-10,10),aspect='equal');axes[1,column].grid(alpha=.2)
    fig.suptitle('Fixed greedy evaluation | same task and 120-decision limit | trajectories are actual physics')
    fig.savefig(out/'fixed_evaluation_paths.png',dpi=180);fig.savefig(out/'fixed_evaluation_paths.svg');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--plot',action='store_true');p.add_argument('--watch',action='store_true')
    p.add_argument('--geometry-review',type=Path,help='Separate verified geometry supplement; preserve original failed status')
    a=p.parse_args()
    root=a.root.resolve();last=None
    queue=root if a.geometry_review is None else a.geometry_review.resolve()
    while True:
        state=json.loads((queue/'status.json').read_text());key=(state['stage'],len(state.get('training_results',[])),len(state.get('evaluation_results',[])))
        if key!=last:
            result,updates,out=summarize(root,a.geometry_review)
            if a.plot and updates:plot(result,updates,out)
            if a.plot and result['fixed_evaluations']:plot_evaluations(result,out)
            print(json.dumps(dict(stage=state['stage'],audited_arms=[r['epochs'] for r in result['arms']],fixed_evaluations=len(result['fixed_evaluations']))),flush=True);last=key
        if not a.watch or state['stage'] in ('comparison_complete','review_required','validation_needs_review'):break
        try:os.kill(state['driver_pid'],0)
        except ProcessLookupError:raise RuntimeError('queue exited without a final state')
        time.sleep(30)


if __name__=='__main__':main()
