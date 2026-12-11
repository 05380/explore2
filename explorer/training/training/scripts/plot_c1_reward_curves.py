#!/usr/bin/env python3
"""Reconstruct real C1a rewards from audited transitions, without running training."""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

TRAINING = Path(__file__).resolve().parents[2]
COLORS = ['#0077BB', '#009988', '#EE7733', '#CC3311', '#EE3377']
GROUPS = ['information', 'connected', 'time', 'travel', 'other_penalties']
LABELS = ['真实新观测', '新安全连通空间', '时间成本', '路程成本', '切换与失败成本']
SOURCES = {}
CHECKS = defaultdict(int)


def read(path):
    SOURCES[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def verify_transition(t):
    parts = t['reward_components']
    expected = dict(time=-.02*t['elapsed_s'], travel=-.02*t['path_length_m'],
        target_switch=-.1*int(t['switched']), planner_failure=-.2*int(t['planner_failed']),
        safety_override=-.2*int(t['safety_overrides'] > 0), terminal_failure=-10.*int(t['terminated']),
        assigned_information=t['assigned_new_sensor_voxels']/500., shared_information=.2*t['new_sensor_voxels']/500.,
        voluntary_wait_abandonment=-.1*len(t['measured_progress_reward']['wait_abandoned_goal_indices']),
        connected_progress=.2*.5**3*t['first_certified_cells_this_step'])
    assert set(parts) == set(expected), 'reward fields changed'
    assert all(math.isclose(parts[k], v, abs_tol=1e-9) for k, v in expected.items()), 'reward formula mismatch'
    assert math.isclose(sum(parts.values()), t['reward'], abs_tol=1e-9)
    CHECKS['transitions_recomputed'] += 1
    return dict(information=parts['assigned_information']+parts['shared_information'],
        connected=parts['connected_progress'], time=parts['time'], travel=parts['travel'],
        other_penalties=sum(parts[k] for k in ['target_switch','planner_failure','safety_override','terminal_failure','voluntary_wait_abandonment']))


def aggregate(transitions):
    groups = [verify_transition(t) for t in transitions]
    result = {k: sum(g[k] for g in groups) for k in GROUPS}
    result.update(episode_return=sum(t['reward'] for t in transitions), new_voxels=sum(t['new_sensor_voxels'] for t in transitions),
        new_safe_cells=sum(t['first_certified_cells_this_step'] for t in transitions), duration_s=sum(t['elapsed_s'] for t in transitions))
    assert math.isclose(result['episode_return'], sum(result[k] for k in GROUPS), abs_tol=1e-8)
    assert len(transitions) == 96 and math.isclose(result['duration_s'], 96., abs_tol=1e-4)
    CHECKS['episodes_checked'] += 1
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def save(fig, output, name):
    fig.savefig(output / (name+'.png'), dpi=450)
    fig.savefig(output / (name+'.svg'))
    plt.close(fig)


def main(output):
    output.mkdir(parents=True, exist_ok=True); data = output/'data'; data.mkdir(exist_ok=True)
    pilot = TRAINING/'runs/exploration_v3/c1_local_move_20261008_4aqw5mmq'
    continuation = TRAINING/'runs/exploration_v3/c1_continue_20261008_t_bcccis'
    for path in [pilot/'verification_20261008.json', continuation/'verification.json']:
        assert read(path)['passed']
    segments = [(0,pilot/'pilot_train')] + [(step-768,continuation/f'train_{step}') for step in [1536,2304,3072,3840]]
    episodes = []; updates = []; contract = None
    for initial,directory in segments:
        summary=read(directory/'summary.json');audit=read(directory/'parallel_audit.json')
        assert summary['passed'] and audit['passed'] and not audit['partial']
        assert summary['initial_train_steps']==initial and summary['completed_steps']==768
        updates.extend(summary['updates'])
        for worker in range(2):
            report=read(directory/f'worker_{worker}/report.json');progress=read(directory/f'worker_{worker}/curriculum_progress_audit.json')
            assert report['passed'] and progress['passed']
            current={k:report['task_config'][k] for k in ['map','sensor','planning','execution','exploration_reward','region_tasks','scene_override','mission']}
            if contract is None:contract=current
            assert current==contract, 'do not mix different tasks/rewards in one curve'
            by_episode={e['episode_id']:e for e in progress['episodes']}
            transitions=report['transitions']
            assert len(transitions)==384 and all(t['phase']=='train' for t in transitions)
            cursor=0
            for e in report['episodes']:
                ts=[t for t in transitions if t['episode_id']==e['episode_id']]
                cursor+=len(ts); stats=aggregate(ts)
                assert math.isclose(stats['episode_return'], e['return_sum'], abs_tol=1e-7)
                pa=by_episode[e['episode_id']]
                assert stats['new_voxels']==pa['new_sensor_voxels'] and stats['new_safe_cells']==pa['first_certified_connected_cells']
                episodes.append(dict(cumulative_environment_steps=initial+2*cursor, segment_end=initial+768, worker=worker,
                    episode_id=e['episode_id'], reached_observed_new_cells=pa['unique_new_cells_at_completed_goals'], **stats))
    episodes.sort(key=lambda e:(e['cumulative_environment_steps'],e['worker']))
    assert len(episodes)==40 and len(updates)==40
    assert [u['cumulative_train_step'] for u in updates]==list(range(96,3841,96))
    fields=['cumulative_train_step','policy_loss','value_loss','entropy','approx_kl','clip_fraction','grad_norm']
    update_rows=[{k:u[k] for k in fields} for u in updates]
    evaluation_paths=[(0,pilot/'before_greedy'),(768,pilot/'after_greedy')]+[(s,continuation/f'eval_{s}_greedy') for s in [1536,2304,3072,3840]]
    evals=[];traces=[];initial_hash=None;physics=None
    for step,directory in evaluation_paths:
        gate=read(directory/'evaluation_gate.json');report=read(directory/'report.json')
        assert gate['passed'] and gate['report_sha256']==SOURCES[str((directory/'report.json').resolve())]
        if initial_hash is None:initial_hash=gate['initial_observation_sha256'];physics=report['config']
        assert gate['initial_observation_sha256']==initial_hash and report['config']==physics
        assert {k:report['task_config'][k] for k in contract}==contract
        stats=aggregate(report['transitions'])
        assert math.isclose(stats['episode_return'],gate['summary']['return_sum'],abs_tol=1e-7)
        evals.append(dict(cumulative_environment_steps=step,reached_observed_new_cells=gate['summary']['distinct_new_cells_with_completed_observation'],**stats))
        if step in (768,3840):
            sums=dict.fromkeys(GROUPS,0.);total=0.;elapsed=0.;vox=0;opened=0
            for t in report['transitions']:
                g=verify_transition(t);total+=t['reward'];elapsed+=t['elapsed_s'];vox+=t['new_sensor_voxels'];opened+=t['first_certified_cells_this_step']
                for k in GROUPS:sums[k]+=g[k]
                traces.append(dict(checkpoint_step=step,elapsed_s=elapsed,cumulative_reward=total,new_voxels=vox,new_safe_cells=opened,**sums))
    write_csv(data/'training_episodes.csv',episodes);write_csv(data/'ppo_updates.csv',update_rows)
    write_csv(data/'matched_evaluations.csv',evals);write_csv(data/'reward_time_traces.csv',traces)
    lines=['# 曲线数据清单','', '全部来自已保存、已审核的 Isaac Sim 实验记录；无模拟曲线或补点。','',
        '| Figure | Data file | Real/mock | Source | Script | Outputs |','|---|---|---|---|---|---|']
    for name,files in [('c1_reward_learning','training_episodes.csv; matched_evaluations.csv'),('c1_reward_evaluation','matched_evaluations.csv'),('c1_reward_time_trace','reward_time_traces.csv'),('c1_ppo_update_diagnostics','ppo_updates.csv')]:
        lines.append(f'| {name} | data/{files} | Real | curve_verification.json 中列出的报告与指纹 | plot_c1_reward_curves.py | {name}.png; {name}.svg |')
    lines+=['','C1 步数不含迁移前的 C0 512 步。两个同期回合的均值用于显示趋势，不是不同训练种子的统计置信区间。','',
        '所有 PNG 为 450 DPI；SVG 为矢量版本。奖励按每条 transition 的实际时间、实际路程和去重新观测重算，且与原记录逐项相等。','',
        '动作熵包含受目标承诺约束的决策；此阶段没有完成目标固定奖励、没有直接的新格到达奖励或全区域完成奖励。']
    (output/'data-manifest.md').write_text('\n'.join(lines)+'\n')
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    assert font.exists(), 'Chinese font required'
    family=FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.titlesize':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.unicode_minus':False,'axes.grid':True,'grid.alpha':.18,'legend.frameon':False,'svg.fonttype':'none'})
    x=sorted({e['cumulative_environment_steps'] for e in episodes})
    mean=lambda k:[np.mean([e[k] for e in episodes if e['cumulative_environment_steps']==s]) for s in x]
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
    ax=axes[0,0];ax.scatter([e['cumulative_environment_steps'] for e in episodes],[e['episode_return'] for e in episodes],s=19,color='#939da7',alpha=.65,label='每个环境的完整回合')
    ax.plot(x,mean('episode_return'),color=COLORS[0],marker='.',label='两个同期回合均值')
    ax.axhline(0,color='#939da7',lw=.7);ax.set(title='训练回合总奖励（每回合 96 s）',ylabel='累计奖励');ax.legend(fontsize=8)
    ax=axes[0,1]
    for k,label,color in zip(GROUPS,LABELS,COLORS):ax.plot(x,mean(k),label=label,color=color,lw=1.3)
    ax.set(title='同一回合奖励分解（两个环境均值）',ylabel='各项累计奖励');ax.legend(fontsize=8,ncol=2)
    ax=axes[1,0];ax.scatter([e['cumulative_environment_steps'] for e in episodes],[e['reached_observed_new_cells'] for e in episodes],s=19,color='#939da7',alpha=.65)
    ax.plot(x,mean('reached_observed_new_cells'),color=COLORS[1],marker='.')
    ax.set(title='训练中实际进入并完成观测的新格',ylabel='不同新格数 / 回合')
    ax=axes[1,1];ex=[e['cumulative_environment_steps'] for e in evals]
    ax.plot(ex,[e['episode_return'] for e in evals],color=COLORS[0],marker='o')
    ax.set(title='固定条件贪心评估（与训练奖励分开）',ylabel='96 s 评估总奖励')
    for ax in axes.flat:ax.set_xlabel('C1 累计环境步（两个环境合计）')
    fig.suptitle('C1a 真实训练记录：3840 步 / 40 个完整回合 / 40 次 PPO 更新\n单个训练种子；灰点为原始回合，折线仅为同期均值，未平滑或补点',fontsize=12)
    save(fig,output,'c1_reward_learning')
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),constrained_layout=True)
    axes[0].plot(ex,[e['episode_return'] for e in evals],marker='o',color=COLORS[0]);axes[0].set(title='总奖励',ylabel='96 s 累计奖励')
    for k,label,color in zip(GROUPS,LABELS,COLORS):axes[1].plot(ex,[e[k] for e in evals],marker='.',color=color,label=label)
    axes[1].set(title='各奖励项');axes[1].legend(fontsize=8)
    axes[2].plot(ex,[e['new_safe_cells'] for e in evals],marker='s',color=COLORS[1],label='新开安全格')
    axes[2].plot(ex,[e['reached_observed_new_cells'] for e in evals],marker='o',color=COLORS[2],label='实际到达观测的新格')
    axes[2].set(title='实际探索进展',ylabel='格数');axes[2].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('C1 累计环境步');ax.set_xticks(ex);ax.tick_params(axis='x',rotation=30)
    fig.suptitle('同起点、同地图、同奖励的独立贪心评估\n0 步表示迁入 C0 权重、尚未训练 C1；此图不代表多布局平均',fontsize=11)
    save(fig,output,'c1_reward_evaluation')
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),constrained_layout=True)
    for step,color in [(768,COLORS[0]),(3840,COLORS[1])]:
        rows=[r for r in traces if r['checkpoint_step']==step];seconds=[r['elapsed_s'] for r in rows]
        for ax,key,title in zip(axes.flat,['cumulative_reward','information','connected','travel'],['累计总奖励','累计真实观测奖励','累计安全连通奖励','累计路程成本']):
            ax.plot(seconds,[r[key] for r in rows],color=color,label=f'{step} 步模型');ax.set(title=title,xlabel='回合内仿真时间 / s',ylabel='累计奖励');ax.legend(fontsize=8)
    fig.suptitle('768 与 3840 步模型：同一个 96 s 评估回合内的奖励来源\n两者时间成本均为 −0.02/s；重复观测不再得到新增信息奖励',fontsize=11)
    save(fig,output,'c1_reward_time_trace')
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),constrained_layout=True)
    for ax,key,title,color in zip(axes.flat,['value_loss','entropy','approx_kl','clip_fraction'],['价值损失（不是任务奖励）','动作分布熵','近似 KL','PPO 裁剪比例'],COLORS):
        ax.plot([u['cumulative_train_step'] for u in updates],[u[key] for u in updates],color=color)
        ax.set(title=title,xlabel='C1 累计环境步',ylabel=key)
    fig.suptitle('PPO 更新诊断：保留全部 40 次更新，不以损失下降代替探索成功\n动作熵包含只能 CONTINUE 等受限决策，不能直接解释成选点多样性',fontsize=11)
    save(fig,output,'c1_ppo_update_diagnostics')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==d for p,d in SOURCES.items())
    summary=dict(passed=True,training_steps=3840,training_episodes=40,updates=40,independent_standard_evaluations=6,
        recomputation_counts=dict(CHECKS),eval_points=evals,
        segments=[dict(end=s,mean_return=float(np.mean([e['episode_return'] for e in episodes if e['segment_end']==s])),
            episodes_with_new_cell_observation=sum(e['reached_observed_new_cells']>0 for e in episodes if e['segment_end']==s)) for s in [768,1536,2304,3072,3840]],
        source_hashes=SOURCES,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Real audited C1a data only. Two parallel independent single-drone worlds, one training seed, no smoothing, no synthetic points. Curves do not establish convergence or multi-agent success.')
    (output/'curve_verification.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_hashes','eval_points']},indent=2,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
