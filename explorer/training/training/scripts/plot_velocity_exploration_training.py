#!/usr/bin/env python3
"""Plot velocity_exploration_v1 training diagnostics from one run chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_chain(paths: list[Path]) -> list[dict]:
    """Merge metrics by update; later files replace overlapping updates."""
    rows: dict[int, dict] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows[int(row["update"])] = row
    return [rows[index] for index in sorted(rows)]


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    selected = [(int(row["update"]), float(row[key])) for row in rows if key in row]
    return [item[0] for item in selected], [item[1] for item in selected]


def draw(ax, rows: list[dict], key: str, label: str, **kwargs) -> None:
    x, y = series(rows, key)
    if x:
        ax.plot(x, y, label=label, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_chain(args.metrics)
    if not rows:
        parser.error("no metric rows found")

    plt.rcParams.update({
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    })
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)

    ax = axes[0, 0]
    draw(ax, rows, "rollout/reward_mean", "mean reward", color="#0072B2")
    ax.set(title="PPO rollout reward", ylabel="reward / agent-step")

    ax = axes[0, 1]
    draw(ax, rows, "reward/information_gain", "information", color="#009E73")
    draw(ax, rows, "reward/rule_potential", "rule potential", color="#E69F00")
    draw(ax, rows, "reward/reference_yaw_style", "yaw style", color="#CC79A7")
    draw(ax, rows, "reward/reference_forward_style", "forward style", color="#56B4E9")
    safety_keys = (
        "reward/near_obstacle", "reward/predictive_obstacle",
        "reward/near_peer", "reward/predictive_peer",
    )
    safety_x, safety_y = [], []
    for row in rows:
        values = [float(row[key]) for key in safety_keys if key in row]
        if values:
            safety_x.append(int(row["update"]))
            safety_y.append(sum(values))
    ax.plot(safety_x, safety_y, label="safety penalties", color="#D55E00")
    ax.set(title="Reward components", ylabel="unscaled component")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    draw(ax, rows, "policy/rollout_entropy", "entropy", color="#CC79A7")
    draw(ax, rows, "policy/reverse_action_fraction", "reverse fraction", color="#E69F00")
    ax.set(title="Policy exploration", ylabel="Gaussian entropy")
    kl = ax.twinx()
    draw(kl, rows, "policy/approx_kl", "approx. KL", color="#56B4E9")
    kl.axhline(0.015, color="#56B4E9", linestyle="--", linewidth=0.8, alpha=0.7)
    kl.set_ylabel("approx. KL")

    ax = axes[1, 1]
    draw(ax, rows, "loss/value", "value", color="#D55E00")
    draw(ax, rows, "loss/policy", "policy", color="#0072B2")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set(title="Optimization losses", ylabel="loss (symlog)")
    ax.legend(frameon=False)

    ax = axes[2, 0]
    draw(ax, rows, "env/home_coverage", "home-region coverage", color="#009E73")
    draw(ax, rows, "env/assigned_information_fraction", "assigned info fraction", color="#E69F00")
    ax.set(title="Responsibility-task progress", xlabel="PPO update", ylabel="fraction")
    ax.legend(frameon=False)

    ax = axes[2, 1]
    draw(ax, rows, "env/radius_q50_m", "radius median", color="#0072B2")
    draw(ax, rows, "env/radius_q90_m", "radius q90", color="#CC79A7")
    ax.set(title="Outward motion and safety", xlabel="PPO update", ylabel="radius (m)")
    collision = ax.twinx()
    draw(collision, rows, "env/collision_rate", "collision rate", color="#D55E00")
    collision.set_ylabel("world collision rate")

    for ax in axes.flat:
        ax.set_xlim(min(int(row["update"]) for row in rows), max(int(row["update"]) for row in rows))
    fig.suptitle(
        f"velocity_exploration_v1: updates {rows[0]['update']}–{rows[-1]['update']} "
        f"({rows[-1]['agent_transitions']:,} transitions)",
        fontsize=12,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({
        "passed": True,
        "output": str(args.output.resolve()),
        "updates": [int(rows[0]["update"]), int(rows[-1]["update"])],
        "agent_transitions": int(rows[-1]["agent_transitions"]),
        "rows": len(rows),
    }))


if __name__ == "__main__":
    main()

