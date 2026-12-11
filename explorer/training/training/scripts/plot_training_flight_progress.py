#!/usr/bin/env python3
"""Read positions from complete training episodes' recorded Isaac depth frames.

This is a 5 Hz motion diagnostic, not a full physics/sensor audit or evaluation.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('progress', type=Path, help='Directory from plot_parallel_training_progress.py')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    snap_bytes = (args.progress / 'snapshot.json').read_bytes()
    ep_bytes = (args.progress / 'episodes.csv').read_bytes()
    snap = json.loads(snap_bytes)
    episodes = list(csv.DictReader(io.StringIO(ep_bytes.decode())))
    task = snap['contract']['task_config']
    hz = task['sensor']['fusion_hz']
    seconds_per_step = 1. / task['planning']['decision_hz']
    steps = snap['contract']['settings']['episode_steps']
    expected_frames = round(steps * seconds_per_step * hz) + 1
    assert steps * seconds_per_step * hz == expected_frames - 1
    east = task['map']['surveyed_launch_max_m'][0]
    offsets = defaultdict(int)
    rows, traces = [], []
    for ep in episodes:
        assert ep['full_horizon'] == 'True' and ep['terminated'] == 'False'
        assert int(ep['steps']) == steps, 'Only contiguous full fixed-horizon episodes supported'
        key = (ep['segment'], int(ep['worker']))
        first = offsets[key]
        positions, times = [], []
        for local in range(expected_frames):
            index = first + local
            path = Path(ep['segment']) / f'worker_{key[1]}' / 'depth_frames' / f'frame_{index:05d}.npz'
            with np.load(path, allow_pickle=False) as frame:
                # Revision 0 anchors a physical/map reset; never join across it.
                assert int(frame['sequence']) == index
                assert int(frame['map_revision_before']) == local
                assert int(frame['map_revision_after']) == local + 1
                positions.append(frame['position'].copy())
                times.append(float(frame['time_s']))
        xyz, t = np.array(positions), np.array(times)
        assert np.isfinite(xyz).all() and np.isfinite(t).all()
        assert np.allclose(np.diff(t), 1. / hz, rtol=0., atol=2e-6)
        assert abs(t[-1] - t[0] - float(ep['elapsed_s'])) < 1e-4
        outside = xyz[:, 0] > east
        launch_lo = np.asarray(task['map']['surveyed_launch_min_m'])
        launch_hi = np.asarray(task['map']['surveyed_launch_max_m'])
        outside_any = np.any((xyz < launch_lo) | (xyz > launch_hi), axis=1)
        face_samples = {f'{axis}_{side}': int((xyz[:, dim] < launch_lo[dim] if side == 'min'
                                             else xyz[:, dim] > launch_hi[dim]).sum())
                        for dim, axis in enumerate(('x', 'y', 'z')) for side in ('min', 'max')}
        any_start = None
        longest_any_sampled = 0.
        for sample_time, yes in zip(t, outside_any):
            if yes:
                if any_start is None:
                    any_start = sample_time
                longest_any_sampled = max(longest_any_sampled, sample_time - any_start)
            else:
                any_start = None
        start = None
        longest_sampled = 0.
        for time, yes in zip(t, outside):
            if yes:
                if start is None:
                    start = time
                longest_sampled = max(longest_sampled, time - start)
            else:
                start = None
        offsets[key] += expected_frames
        row = dict(segment=ep['segment'], worker=key[1], episode_id=ep['episode_id'],
                   cumulative_steps=int(ep['cumulative_steps']), episode_return=float(ep['episode_return']),
                   frame_count=len(t), first_frame=first, last_frame=first + len(t) - 1,
                   actual_max_x_m=float(xyz[:, 0].max()), actual_max_y_m=float(xyz[:, 1].max()),
                   samples_outside_any_launch_face=int(outside_any.sum()),
                   has_any_outside_sample=bool(outside_any.any()),
                   longest_consecutive_any_outside_sample_span_s=longest_any_sampled,
                   **{f'samples_beyond_{face}': count for face, count in face_samples.items()},
                   samples_east_of_launch=int(outside.sum()),
                   has_east_sample=bool(outside.any()),
                   has_half_m_beyond_launch_sample=bool((xyz[:, 0] >= east + .5).any()),
                   longest_consecutive_east_sample_span_s=longest_sampled,
                   metadata_sha256=hashlib.sha256(np.column_stack([t, xyz]).tobytes()).hexdigest())
        rows.append(row)
        traces.append(dict(row=row, xyz=xyz, t=t))
    assert len(rows) == snap['full_episodes']
    groups = sorted({r['cumulative_steps'] for r in rows})
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, len(groups), figsize=(max(7.5, 5 * len(groups)), 6.2), squeeze=False, constrained_layout=True)
    lower = task['map']['surveyed_launch_min_m']
    upper = task['map']['surveyed_launch_max_m']
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    for ax, group in zip(axes.flat, groups):
        region_cfg = task.get('region_tasks', {})
        cycle = region_cfg.get('training_region_cycle', [])
        if len(cycle) == 1:
            region = region_cfg['regions'][cycle[0]]
            lo, hi = region['lower'], region['upper']
            ax.add_patch(Rectangle(lo[:2], hi[0]-lo[0], hi[1]-lo[1],
                                   facecolor='#dbeeff', edgecolor='#0072B2', ls=':',
                                   alpha=.65, label='责任区（逻辑任务范围）', zorder=0))
        ax.add_patch(Rectangle(lower[:2], upper[0] - lower[0], upper[1] - lower[1],
                               facecolor='#eeeeee', edgecolor='#888888', ls='--', zorder=0))
        for obstacle in task['scene_override']['obstacles']:
            if 'ceiling' in obstacle['name']:
                continue
            pos, size = obstacle['position_m'], obstacle['size_m']
            ax.add_patch(Rectangle((pos[0] - size[0] / 2, pos[1] - size[1] / 2), size[0], size[1], color='#555555'))
        for trace in traces:
            if trace['row']['cumulative_steps'] != group:
                continue
            worker, xyz = trace['row']['worker'], trace['xyz']
            ax.plot(xyz[:, 0], xyz[:, 1], color=colors[worker], lw=.8, alpha=.8, label=f'环境 {worker}')
        ax.scatter([0], [0], marker='*', color='black', s=75, zorder=5)
        group_rows = [r for r in rows if r['cumulative_steps'] == group]
        ax.set(title=f'回合结束于累计 {group} 步\n{sum(r["has_half_m_beyond_launch_sample"] for r in group_rows)}/{len(group_rows)} 回合实测 x≥{east + .5:g} m',
               xlabel='实际位置 x / m', ylabel='实际位置 y / m', xlim=(-4.3, 6.3), ylim=(-4.3, 4.3), aspect='equal')
        ax.legend(fontsize=8, loc='lower right')
    fig.suptitle('完整训练回合的实际飞行轨迹（独立单机环境）\n灰框：起飞区；深灰：障碍物包围框投影；位姿采样：5 Hz\n轨迹出区不等于探索完成；独立评估与完整安全审核待完成', fontsize=12)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / 'training_flight_paths.png', dpi=150)
    plt.close(fig)
    with (args.output / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = dict(cumulative_saved_steps=snap['cumulative_steps'], source_snapshot_utc=snap['snapshot_utc'],
                  episodes=len(rows), frames=sum(r['frame_count'] for r in rows),
                  episodes_with_east_samples=sum(r['has_east_sample'] for r in rows),
                  episodes_with_any_outside_samples=sum(r['has_any_outside_sample'] for r in rows),
                  episodes_with_north_samples=sum(r['samples_beyond_y_max'] > 0 for r in rows),
                  maximum_actual_y_m=max(r['actual_max_y_m'] for r in rows),
                  longest_consecutive_any_outside_sample_span_s=max(r['longest_consecutive_any_outside_sample_span_s'] for r in rows),
                  episodes_at_least_half_m_beyond_launch=sum(r['has_half_m_beyond_launch_sample'] for r in rows),
                  beyond_launch_threshold_x_m=east + .5,
                  maximum_actual_x_m=max(r['actual_max_x_m'] for r in rows),
                  source_progress=str(args.progress.resolve()), source_snapshot_sha256=hashlib.sha256(snap_bytes).hexdigest(),
                  source_episodes_sha256=hashlib.sha256(ep_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Training episodes only. Recorded actual body positions at sensor frequency. '
                        'Between-frame continuity, flight safety and successful novel observation require full native audits. '
                        'A trajectory crossing is not completion of an exploration task.', rows=rows)
    (args.output / 'source_snapshot.json').write_bytes(snap_bytes)
    (args.output / 'source_episodes.csv').write_bytes(ep_bytes)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
