#!/usr/bin/env python3
"""Snapshot saved parallel PPO rollouts without touching the live trainer."""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(runs):
    batches, episodes, sources = [], [], []
    contract = None
    previous_end = None
    for directory in runs:
        # Status is atomically published after the checkpoint and rollout.
        status_bytes = (directory / 'run_status.json').read_bytes()
        status = json.loads(status_bytes)
        progress_bytes = (directory / 'progress.jsonl').read_bytes()
        # Ignore a concurrently written, incomplete final line.
        progress = [json.loads(line) for line in progress_bytes.split(b'\n')[:-1]]
        current = json.loads(json.dumps({k: status[k] for k in ('task_config', 'config', 'settings')}))
        current['task_config']['candidate_ppo'].pop('total_steps', None)
        current['settings'].pop('total_steps', None)
        if contract is None:
            contract = current
        require(current == contract, 'Cannot combine different tasks, rewards or PPO settings')
        initial = status['initial_train_steps']
        require(previous_end is None or initial == previous_end, 'Non-contiguous training segments')
        count = min(len(status['updates']), len(progress))
        require(count > 0, f'No published updates: {directory}')
        workers = status['collection']['workers']
        episode_steps = status['settings']['episode_steps']
        active, done, totals = {}, set(), {}
        prefix_bytes = b'\n'.join(progress_bytes.split(b'\n')[:count]) + b'\n'
        source = dict(directory=str(directory), status_snapshot=status,
                      status_sha256=hashlib.sha256(status_bytes).hexdigest(),
                      progress_prefix_sha256=hashlib.sha256(prefix_bytes).hexdigest(),
                      published_updates=count, rollouts={})
        for version in range(count):
            update, logged = status['updates'][version], progress[version]
            require(update == logged['update'], 'Status/progress update mismatch')
            path = directory / 'rollouts' / f'update_{version:05d}.npz'
            raw = path.read_bytes()
            source['rollouts'][str(path)] = hashlib.sha256(raw).hexdigest()
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                rewards = data['reward']
                n = len(rewards)
                step = update['cumulative_train_step']
                require(np.isfinite(rewards).all(), 'Non-finite reward')
                require(n == update['samples'] and n == np.prod(data['trajectory_shape']), 'Batch size mismatch')
                require(np.array_equal(data['worker_id'], np.tile(np.arange(workers), n // workers)), 'Unexpected sample order')
                require(step == initial + (version + 1) * n, 'Unexpected step counter')
                require(np.all(data['policy_version'] == version), 'Policy version mismatch')
                actions, mask = data['action'], data['action_mask']
                slots = mask.shape[1] - 2
                require(mask[np.arange(n), actions].all(), 'Invalid masked action')
                forced = (mask.sum(axis=1) == 1) & mask[:, -1]
                delta = {key: value - totals.get(key, 0) for key, value in logged['totals'].items()}
                require(all(value >= 0 for value in delta.values()), 'Counter moved backwards')
                for key, actual in [('pose_selections', (actions < slots).sum()),
                                    ('wait_steps', (actions == slots + 1).sum()),
                                    ('forced_wait_steps', forced.sum()),
                                    ('target_choice_opportunities', (mask[:, :slots].sum(1) > 1).sum())]:
                    require(delta[key] == actual, f'Action count mismatch: {key}')
                row = dict(cumulative_steps=step, segment=str(directory), samples=n,
                           batch_mean_reward=float(rewards.mean()), batch_reward_sum=float(rewards.sum()),
                           **delta, voluntary_wait_steps=int(((actions == slots + 1) & ~forced).sum()),
                           terminated_steps=int(data['terminated'].sum()),
                           value_loss=update['value_loss'], approx_kl=update['approx_kl'],
                           clip_fraction=update['clip_fraction'])
                batches.append(row)
                totals = logged['totals']
                for i, reward in enumerate(rewards):
                    key = (int(data['worker_id'][i]), str(data['episode_id'][i]))
                    require(key not in done, 'Samples found after episode end')
                    episode = active.setdefault(key, dict(segment=str(directory), worker=key[0], episode_id=key[1],
                                                         steps=0, elapsed_s=0., episode_return=0.))
                    episode['steps'] += 1
                    episode['elapsed_s'] += float(data['elapsed'][i])
                    episode['episode_return'] += float(reward)
                    if data['terminated'][i] or data['truncated'][i]:
                        episode.update(cumulative_steps=step - n + (i // workers + 1) * workers,
                                       full_horizon=bool(data['truncated'][i] and not data['terminated'][i]
                                                         and episode['steps'] == episode_steps),
                                       terminated=bool(data['terminated'][i]))
                        episodes.append(episode)
                        done.add(key)
                        del active[key]
        source['unfinished_episodes_excluded'] = list(active.values())
        previous_end = batches[-1]['cumulative_steps']
        sources.append(source)
    return batches, episodes, sources, contract


def plot(batches, episodes, sources, output):
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .18})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    x = [r['cumulative_steps'] for r in batches]
    full = [r for r in episodes if r['full_horizon']]
    ax = axes[0, 0]
    ax.scatter([r['cumulative_steps'] for r in full], [r['episode_return'] for r in full],
               color='#999999', s=22, label='每个独立环境')
    ends = sorted({r['cumulative_steps'] for r in full})
    ax.plot(ends, [np.mean([r['episode_return'] for r in full if r['cumulative_steps'] == end]) for end in ends],
            'o-', color='#0072B2', label='同结束时刻的环境均值')
    ax.set(title='完整回合总奖励（不含未结束尾段）', ylabel='回合奖励')
    ax.legend(fontsize=8)
    panels = [
        (axes[0, 1], [('batch_mean_reward', '每步奖励', '#0072B2')], '每批采样的平均奖励', '奖励 / 步'),
        (axes[0, 2], [('new_sensor_voxels', '新观测体素', '#009E73')], '每批新增观测（各环境合计）', '体素数'),
        (axes[1, 0], [('first_connected_cells', '新增安全连通格', '#009E73')], '每批新增连通格（各环境合计）', '格数'),
        (axes[1, 1], [('pose_selections', '选择 POSE', '#0072B2'), ('completed_goals', '完成目标', '#009E73'),
                      ('voluntary_wait_steps', '自主 WAIT', '#D55E00')], '每批动作与目标执行计数', '次数'),
        (axes[1, 2], [('approx_kl', '近似 KL', '#CC79A7')], 'PPO 更新幅度', '近似 KL'),
    ]
    for ax, fields, title, ylabel in panels:
        for field, label, color in fields:
            ax.plot(x, [r[field] for r in batches], '.-', label=label, color=color)
        ax.set(title=title, ylabel=ylabel)
        if len(fields) > 1:
            ax.legend(fontsize=8)
    for ax in axes.flat:
        for source in sources[1:]:
            ax.axvline(source['status_snapshot']['initial_train_steps'], color='#888888', ls='--', lw=.8)
        ax.set_xlabel('本课程累计采样步（所有环境合计）')
    fig.suptitle(f'当前训练快照：{x[-1]:,} 步 / {len(batches)} 次 PPO 更新 / {len(full)} 个完整回合\n'
                 '实线为原始记录，未平滑；虚线为续训边界（地图重新开始）；训练曲线不代表独立评估结果', fontsize=12)
    fig.savefig(output / 'training_progress.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Chronologically contiguous parallel training directories')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = [p.resolve() for p in args.runs]
    output = args.output.resolve()
    batches, episodes, sources, contract = snapshot(runs)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'batches.csv', batches)
    write_csv(output / 'episodes.csv', episodes)
    plot(batches, episodes, sources, output)
    summary = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(), cumulative_steps=batches[-1]['cumulative_steps'],
                   updates=len(batches), full_episodes=sum(r['full_horizon'] for r in episodes),
                   physical_terminations=sum(r['terminated_steps'] for r in batches),
                   reward_version=contract['task_config']['exploration_reward']['version'],
                   scope='Saved rollout/progress consistency only; unfinished episodes excluded from episode curve. '
                         'Per-batch novelty counters sum independent worlds and reset maps, not single-map coverage. '
                         'Does not replace native sensor audits or independent policy evaluations.',
                   contract=contract, sources=sources,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'snapshot.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('contract', 'sources')}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
