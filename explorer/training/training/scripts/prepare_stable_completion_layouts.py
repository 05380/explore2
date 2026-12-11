#!/usr/bin/env python3
"""Prepare fixed-layout task configs for stable-completion validation."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(base: Path, sources: list[Path], output: Path) -> dict:
    base = base.resolve()
    task = yaml.safe_load(base.read_text())
    if task["map"]["classification"]["version"] != "margin_hysteresis_v1":
        raise ValueError("margin hysteresis base required")
    if task["task_completion"]["version"] != "observed_task_completion_v2":
        raise ValueError("label-stable completion v2 base required")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source in sources:
        source = source.resolve()
        report_path = source / "report.json"
        report = json.loads(report_path.read_text())
        source_task = report["task_config"]
        if source_task["schema"] != task["schema"]:
            raise ValueError("policy schema differs")
        if source_task["map"]["shape"] != task["map"]["shape"]:
            raise ValueError("map geometry differs")
        if source_task["region_tasks"] != task["region_tasks"]:
            raise ValueError("task assignment differs")
        seed = int(source.name.split("seed", 1)[1].split("_", 1)[0])
        prepared = json.loads(json.dumps(task))
        prepared["scene_override"] = source_task["scene_override"]
        destination = output / f"seed{seed}_task.yaml"
        destination.write_text(yaml.safe_dump(prepared, sort_keys=False))
        rows.append(
            {
                "seed": seed,
                "source_directory": str(source),
                "source_report_sha256": _sha256(report_path),
                "task_config": str(destination),
                "task_config_sha256": _sha256(destination),
                "initial_observation_sha256": report["comparison_summary"][
                    "initial_observation_sha256"
                ],
            }
        )
    result = {
        "version": "stable_completion_fixed_layouts_v1",
        "base_task_config": str(base),
        "base_task_config_sha256": _sha256(base),
        "cases": sorted(rows, key=lambda row: row["seed"]),
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
