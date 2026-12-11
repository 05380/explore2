#!/usr/bin/env python3
"""Plot an audited before/after fixed-policy pair, never a training curve."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(directory, output):
    comparison = json.loads((directory / "comparison.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    if not comparison["passed"] or not all(comparison["checks"].values()):
        raise ValueError("completed matched independent audits required")
    reports = []
    sources = {}
    for label in ("before", "after"):
        path = directory / label / "report.json"
        gate_path = directory / label / "evaluation_gate.json"
        gate = json.loads(gate_path.read_text())
        result = comparison["results"][label]
        report_hash = digest(path)
        if (not gate["passed"] or report_hash != gate["report_sha256"]
                or report_hash != result["productivity"]["report_sha256"]
                or report_hash != result["outward"]["source_sha256"]["report"]
                or digest(gate_path) != result["productivity"]["gate_sha256"]):
            raise ValueError("report/audit/diagnosis changed after comparison")
        reports.append(json.loads(path.read_text()))
        sources[label] = dict(report=report_hash, gate=digest(gate_path))
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .17})
    colors = ["#0072B2", "#D55E00"]
    labels = ["本轮共同起点", f"本轮新增 {protocol['source_training_steps']:,} 步后"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for key, report, label, color in zip(("before", "after"), reports, labels, colors):
        transitions = report["transitions"]
        if len(transitions) != protocol["seconds_per_episode"]:
            raise ValueError("incomplete fixed-policy episode")
        t0 = transitions[0]["start_time_s"]
        times = [t["end_time_s"] - t0 for t in transitions]
        for ax, field in zip(axes[0], ("new_sensor_voxels", "assigned_new_sensor_voxels")):
            ax.plot(times, np.cumsum([t[field] for t in transitions]), color=color, label=label)
        # Each trace row is the actual native state at a control boundary.
        xy = np.array([row["position_m"][:2] for row in report["trace"]])
        axes[1, 0].plot(xy[:, 0], xy[:, 1], lw=1.1, alpha=.8, color=color, label=label)
        axes[1, 0].scatter(*xy[0], marker="o", s=38, color=color, zorder=5)
        axes[1, 0].scatter(*xy[-1], marker="x", s=55, color=color, zorder=5)
        windows = comparison["results"][key]["productivity"]["windows"]
        centers = [(w["first_step"] + w["last_step_exclusive"]) / 2 for w in windows]
        empty = [w["completed_goals_zero_progress"] for w in windows]
        completed = [w["completed_goals"] for w in windows]
        fraction = [a / b if b else np.nan for a, b in zip(empty, completed)]
        axes[1, 1].plot(centers, fraction, "o-", color=color, label=label)
        other = comparison["results"]["after" if key == "before" else "before"]["productivity"]["windows"]
        for index, (x, y, a, b) in enumerate(zip(centers, fraction, empty, completed)):
            if b:
                other_count = other[index]["completed_goals"]
                other_y = other[index]["completed_goals_zero_progress"] / other_count if other_count else np.nan
                above = y > other_y or (y == other_y and key == "before") or not np.isfinite(other_y)
                offset = 8 if above else -14
                axes[1, 1].annotate(f"{a}/{b}", (x, y), xytext=(0, offset),
                    textcoords="offset points", ha="center", fontsize=8, color=color)
    config = reports[0]["task_config"]
    for obstacle in config["scene_override"]["obstacles"]:
        if "ceiling" in obstacle["name"] or obstacle["shape"] != "box":
            continue
        x, y = obstacle["position_m"][:2]; sx, sy = obstacle["size_m"][:2]
        axes[1, 0].add_patch(Rectangle((x-sx/2, y-sy/2), sx, sy, color="#333333", alpha=.6))
    lower = config["map"]["surveyed_launch_min_m"]
    upper = config["map"]["surveyed_launch_max_m"]
    axes[1, 0].add_patch(Rectangle(lower[:2], upper[0]-lower[0], upper[1]-lower[1],
        fill=False, ec="#777777", ls="--", lw=1, label="起飞先验范围"))
    region = config["region_tasks"]["regions"][config["region_tasks"]["evaluation_region"]]
    lower, upper = region["lower"], region["upper"]
    axes[1, 0].add_patch(Rectangle(lower[:2], upper[0]-lower[0], upper[1]-lower[1],
        fill=False, ec="#009E73", ls=":", lw=2, label="逻辑责任区"))
    axes[0, 0].set(title="全场累计真实新增观测", xlabel="回合时间 / s", ylabel="去重体素数")
    axes[0, 1].set(title="责任区累计真实新增观测", xlabel="回合时间 / s", ylabel="去重体素数")
    axes[1, 0].set(title="实际飞行轨迹（圆点起点，叉号终点）", xlabel="x / m", ylabel="y / m", aspect="equal")
    axes[1, 1].set(title="每 60 s 无实测进展的完成目标比例", xlabel="回合时间 / s",
        ylabel="无增益完成数 / 全部完成数", ylim=(-.08, 1.08), xlim=(0, 360))
    for ax in axes.flat:
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"同场景固定模型对照 · 采样种子 {protocol['seed']} · 每模型 1 个 360 s 回合\n"
        "属于诊断样本，不是学习曲线、全图完成率或多机探索结果", fontsize=13)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "paired_evaluation.png", dpi=160)
    fig.savefig(output / "paired_evaluation.svg")
    plt.close(fig)
    sources.update(comparison=digest(directory / "comparison.json"),
        protocol=digest(directory / "protocol.json"), script=digest(Path(__file__)))
    (output / "plot_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(output / "paired_evaluation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.directory, args.output)
