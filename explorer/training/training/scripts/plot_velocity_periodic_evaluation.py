#!/usr/bin/env python3
"""Plot actual independent first-mission evaluation trends from JSONL."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.metrics.read_text().splitlines()]
    if not rows:
        raise ValueError('no real evaluation measurements')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = [r['long_run_update'] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for ax, fields, title in (
        (axes[0,0], ['final_coverage_mean', 'final_coverage_min', 'weakest_region_coverage_mean'], 'Final map coverage'),
        (axes[0,1], ['success_rate', 'collision_free_rate'], 'Independent mission results'),
        (axes[1,0], ['static_collision_missions', 'peer_collision_missions', 'timeout_missions'], 'Failed missions per evaluation'),
        (axes[1,1], ['mean_body_vx_mps'], 'Measured forward speed (m/s)'),
    ):
        for field in fields:
            ax.plot(x, [r[field] for r in rows], marker='.', label=field)
        ax.set(title=title, xlabel='Additional PPO updates')
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    targets = {r.get('target_coverage', .9) for r in rows}
    if len(targets) != 1:
        raise ValueError('cannot plot different mission targets as the same evaluation series')
    target = targets.pop()
    axes[0,0].axhline(target, color='black', linestyle='--', label=f'{target:.0%} target')
    if target < 1.:
        axes[0,0].axhline(1., color='gray', linestyle=':', linewidth=.8, label='100% optional')
    axes[0,0].legend(fontsize=7)
    axes[0,0].set_ylim(0, 1.03)
    axes[0,1].set_ylim(-.03, 1.03)
    fig.suptitle('Frozen deterministic policy: one swarm world / first mission / fixed validation maps')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    fig.savefig(args.output.with_suffix('.svg'))
    plt.close(fig)


if __name__ == '__main__':
    main()
