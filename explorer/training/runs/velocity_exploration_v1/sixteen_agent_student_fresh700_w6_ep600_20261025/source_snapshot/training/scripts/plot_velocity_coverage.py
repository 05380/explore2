#!/usr/bin/env python3
"""Plot measured coverage curves and pre-reset horizontal map snapshots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    outputs = []
    for report_path in args.evaluations:
        report = json.loads(report_path.read_text())
        diagnostic = report["coverage_diagnostics"]
        samples = diagnostic["samples"]
        time = np.array([s["time_s"] for s in samples])
        coverage = np.array([s["whole_map_coverage"] for s in samples])
        regions = np.array([s["region_coverage"] for s in samples])
        dt = np.array([s["interval_seconds"] for s in samples])
        columns = np.array([s["new_columns_since_previous_sample"] for s in samples])
        maps = np.load(diagnostic["map_snapshots"])
        resolution = float(maps["resolution_m"])
        model_label = "untrained" if report["checkpoint_update"] == 0 else f"u{report['checkpoint_update']}"
        label = f"{model_label}, seed {report['layout_seed']}, {report['episode_seconds']:g} s"
        line, = axes[0].plot(time, coverage.mean(1) * 100, label=label)
        axes[0].plot(time, regions.min(2).mean(1) * 100, color=line.get_color(), ls="--", alpha=.7)
        rate = columns.mean(1) * resolution ** 2 / dt
        axes[1].plot(time, rate, label=label, color=line.get_color())

        metadata = diagnostic["snapshot_metadata"]
        if not metadata:
            continue
        last_by_world = {}
        for snapshot in metadata:
            last_by_world[snapshot["world"]] = snapshot
        count = len(last_by_world)
        ncols = min(4, count)
        nrows = (count + ncols - 1) // ncols
        map_fig, map_axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                                        squeeze=False, constrained_layout=True)
        origin = maps["origin_xyz_m"]
        region_ids = maps["region_ids"]
        extent = [origin[0], origin[0] + region_ids.shape[1] * resolution,
                  origin[1], origin[1] + region_ids.shape[0] * resolution]
        for ax, (world, snapshot) in zip(map_axes.flat, sorted(last_by_world.items())):
            key = snapshot["key"]
            image = maps[f"{key}_known"].astype(np.uint8)
            image[maps[f"{key}_frontier"]] = 2
            ax.imshow(image, origin="lower", extent=extent, interpolation="nearest", vmin=0, vmax=2,
                      cmap=ListedColormap(["#343A40", "#E9ECEF", "#E69F00"]))
            for agent in range(report["agents_per_world"]):
                path = [s["positions"][world][agent][:2] for s in report["trajectory_samples"]
                        if s["time_s"] <= snapshot["time_s"]
                        and s["episode_ids"][world] == snapshot["episode_id"]]
                if path:
                    path = np.array(path)
                    ax.plot(path[:, 0], path[:, 1], lw=.9, label=f"drone {agent}")
            ax.set_title(f"world {world}, episode {snapshot['episode_id']}, t={snapshot['time_s']:g}s")
            ax.set(xlabel="x (m)", ylabel="y (m)", xlim=extent[:2], ylim=extent[2:])
        for ax in list(map_axes.flat)[count:]:
            ax.set_visible(False)
        update = report["checkpoint_update"]
        qualifier = "UNTRAINED INTEGRATION CHECK" if update == 0 else f"checkpoint update {update}"
        map_fig.suptitle(
            f"{qualifier}\n{label}\nDark: unknown; light: observed XY; orange: raw frontier.", fontsize=9
        )
        target = args.output_dir / f"{report_path.stem}_maps.png"
        map_fig.savefig(target, dpi=140, bbox_inches="tight")
        plt.close(map_fig)
        outputs.append(str(target.resolve()))
    axes[0].set(xlabel="simulation time (s)", ylabel="horizontal coverage (%)",
                title="Solid: whole area; dashed: weakest region mean")
    axes[1].set(xlabel="simulation time (s)", ylabel="new area (m²/s/world)",
                title="First-observed horizontal area rate")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Coverage of current episode maps; independent resets may reduce the mean")
    target = args.output_dir / "coverage_curves.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    outputs.append(str(target.resolve()))
    print(json.dumps({"passed": True, "figures": outputs}))


if __name__ == "__main__":
    main()
