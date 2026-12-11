#!/usr/bin/env python3
"""Evaluate a frozen velocity checkpoint at two physical episode deadlines."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exploration_velocity_three_agent_obstacle_margin_long.yaml")
    parser.add_argument("--isaac-config", type=Path, default=ROOT / "configs/isaac_single.yaml")
    parser.add_argument("--durations", type=float, nargs=2, default=[240., 480.])
    parser.add_argument("--layout-seeds", type=int, nargs="+", default=[20261015, 20261008])
    parser.add_argument("--num-worlds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legacy-hummingbird", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint missing: {args.checkpoint}; original weights are required for a frozen-policy comparison")
    if args.output_dir.exists():
        parser.error("use a new output directory")
    if not (0 < args.durations[0] < args.durations[1]) or args.num_worlds < 1:
        parser.error("need increasing positive durations and positive world count")
    from racer_rmappo.velocity_coverage_diagnostics import compare_duration_reports, evaluation_episode_steps
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    config = load_velocity_exploration_config(args.config)
    steps = [evaluation_episode_steps(config["timing"]["policy_hz"], 1, s) for s in args.durations]
    args.output_dir.mkdir(parents=True)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    manifest = {
        "schema": "velocity_duration_comparison_v1", "passed": False,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest,
        "durations_s": args.durations, "comparisons": [],
    }
    summary = args.output_dir / "comparison.json"
    summary.write_text(json.dumps(manifest, indent=2) + "\n")
    for layout_seed in args.layout_seeds:
        evaluations = []
        for duration, count in zip(args.durations, steps):
            output = args.output_dir / f"seed{layout_seed}_{duration:g}s.json"
            command = [str(ROOT / "training/scripts/run_navrl_isaac_python.sh"),
                       str(ROOT / "training/scripts/evaluate_velocity_exploration.py"),
                       "--config", str(args.config.resolve()),
                       "--isaac-config", str(args.isaac_config.resolve()),
                       "--checkpoint", str(args.checkpoint.resolve()),
                       "--num-worlds", str(args.num_worlds), "--steps", str(count),
                       "--episode-seconds", str(duration), "--layout-seed", str(layout_seed),
                       "--seed", str(args.seed), "--output", str(output.resolve())]
            if args.legacy_hummingbird:
                command.append("--legacy-hummingbird")
            print(json.dumps({"starting": command}), flush=True)
            with output.with_suffix(".log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not output.is_file():
                raise RuntimeError(f"evaluation failed; see {output.with_suffix('.log')}")
            evaluations.append(json.loads(output.read_text()))
        comparison = compare_duration_reports(*evaluations)
        comparison["layout_seed"] = layout_seed
        manifest["comparisons"].append(comparison)
        summary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if not comparison["prefix_passed"]:
            raise RuntimeError("common trajectory prefix differs; coverage change cannot be attributed to extra flight time")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError("checkpoint changed during the comparison")
    manifest["passed"] = True
    summary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "summary": str(summary.resolve())}), flush=True)


if __name__ == "__main__":
    main()
