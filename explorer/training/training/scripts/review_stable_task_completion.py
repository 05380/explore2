#!/usr/bin/env python3
"""Review strict task completion before and after map-classification stabilization.

Each pair must use the same fixed Isaac layout and the same policy checkpoint.
The review establishes map/completion interface behavior only: it does not
claim a PPO learning improvement, whole-scene exploration, or swarm success.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(directory: Path, *, require_label_audit: bool) -> dict:
    directory = directory.resolve()
    paths = {
        "report": directory / "report.json",
        "gate": directory / "evaluation_gate.json",
        "completion": directory / "task_completion_audit.json",
    }
    if require_label_audit:
        paths["label"] = directory / "task_classification_stability_audit.json"
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    data.update(
        directory=str(directory),
        hashes={name: _sha256(path) for name, path in paths.items()},
    )
    return data


def _final_status(run: dict) -> dict:
    return run["completion"]["episodes"][0]["final_status"]


def _metrics(run: dict) -> dict:
    gate = run["gate"]
    status = _final_status(run)
    summary = gate["summary"]
    return {
        "decisions": summary["eval_steps"],
        "path_length_m": summary["path_length_m"],
        "new_sensor_voxels": summary["new_sensor_voxels"],
        "assigned_new_sensor_voxels": summary["assigned_new_sensor_voxels"],
        "completed_goals": summary["completed_goals"],
        "planner_failures": summary["planner_failures"],
        "safety_overrides": summary["safety_overrides"],
        "minimum_outer_gap_m": summary["run_minimum_outer_gap_m"],
        "classified_cells": status["observed_classified_cells"],
        "task_cells": status["task_cells"],
        "stable_seconds": status["stable_seconds"],
        "strict_complete": status["complete"],
    }


def _evaluation_ast(directory: str) -> str:
    """Ignore checkpoint-writing functions that candidate_compare never calls."""
    path = (
        Path(directory)
        / "source_snapshot/training/racer_rmappo/candidate_ppo.py"
    )
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"save_checkpoint", "run_candidate_ppo"}
        )
    ]
    return ast.dump(tree, include_attributes=False)


def review(old_directories: list[Path], new_directories: list[Path], output: Path) -> dict:
    if len(old_directories) != 3 or len(new_directories) != 3:
        raise ValueError("exactly three old/new fixed-layout runs are required")
    old_runs = [_load(path, require_label_audit=False) for path in old_directories]
    new_runs = [_load(path, require_label_audit=True) for path in new_directories]
    rows = []
    for old, new in zip(old_runs, new_runs):
        old_report, new_report = old["report"], new["report"]
        old_status, new_status = _final_status(old), _final_status(new)
        source = Path(old["directory"]).name
        seed = int(source.split("seed", 1)[1].split("_", 1)[0])
        if f"seed{seed}" not in Path(new["directory"]).name:
            raise ValueError("old/new seed order differs")
        pair_checks = {
            "same_checkpoint": old_report["comparison_checkpoint"]
            == new_report["comparison_checkpoint"],
            "same_fixed_scene": old_report["task_config"]["scene_override"]
            == new_report["task_config"]["scene_override"],
            "same_initial_observation": old["gate"]["initial_observation_sha256"]
            == new["gate"]["initial_observation_sha256"],
            "old_native_audit_passes": bool(
                old_report["passed"]
                and old["gate"]["passed"]
                and old["completion"]["passed"]
            ),
            "old_is_strictly_incomplete": bool(
                old_status["task_cells"] == 500
                and old_status["observed_classified_cells"] == 499
                and not old_status["complete"]
            ),
            "new_native_audits_pass": bool(
                new_report["passed"]
                and new["gate"]["passed"]
                and new["completion"]["passed"]
                and new["label"]["passed"]
            ),
            "new_uses_margin_hysteresis": new_report["task_config"]["map"]
            .get("classification", {})
            .get("version")
            == "margin_hysteresis_v1",
            "new_uses_label_stable_completion": new_report["task_config"]
            ["task_completion"]["version"]
            == "observed_task_completion_v2",
            "new_strict_completion_is_independently_proven": bool(
                new_status["task_cells"] == 500
                and new_status["observed_classified_cells"] == 500
                and new_status["complete"]
                and new["gate"]["region_completion_proven"]
                and new["label"]["recorded_completion_also_meets_label_stability"]
            ),
            "new_has_no_planner_or_safety_failure": bool(
                new["gate"]["summary"]["planner_failures"] == 0
                and new["gate"]["summary"]["safety_overrides"] == 0
            ),
        }
        rows.append(
            {
                "seed": seed,
                "passed": all(pair_checks.values()),
                "checks": pair_checks,
                "old": {
                    "directory": old["directory"],
                    "hashes": old["hashes"],
                    "metrics": _metrics(old),
                },
                "new": {
                    "directory": new["directory"],
                    "hashes": new["hashes"],
                    "metrics": _metrics(new),
                    "first_label_stable_completion_time_s": new["label"]
                    ["first_full_label_unchanged_completion_time_s"],
                    "classification_changes_while_full_and_arrived": new["label"]
                    ["classification_changes_while_full_and_arrived"],
                    "outward_gate_passed": new["gate"]["outward_gate_passed"],
                },
            }
        )
    seeds = [row["seed"] for row in rows]
    new_source_maps = [run["report"]["source_sha256"] for run in new_runs]
    shared_runtime_keys = set.intersection(*(set(row) for row in new_source_maps))
    common_runtime_sources_equal = all(
        len({row[key] for row in new_source_maps}) == 1
        for key in shared_runtime_keys
        if key != "training/racer_rmappo/candidate_ppo.py"
    )
    checks = {
        "seeds_are_17_41_73": seeds == [17, 41, 73],
        "all_fixed_layout_pairs_pass": all(row["passed"] for row in rows),
        "one_unchanged_checkpoint_across_all_runs": len(
            {
                run["report"]["comparison_checkpoint"]["sha256"]
                for run in old_runs + new_runs
            }
        )
        == 1,
        "common_runtime_sources_equal": common_runtime_sources_equal,
        "candidate_evaluation_logic_equal": len(
            {_evaluation_ast(run["directory"]) for run in new_runs}
        )
        == 1,
    }
    result = {
        "version": "stable_task_completion_native_review_v1",
        "scope": __doc__,
        "passed": all(checks.values()),
        "checks": checks,
        "configuration": {
            "map_classification": "margin_hysteresis_v1",
            "task_completion": "observed_task_completion_v2",
            "required_label_stable_seconds": 2.0,
            "decision_hz": 1.0,
        },
        "cases": rows,
        "interpretation": {
            "supported": (
                "The unchanged epoch-4 policy reaches independently reconstructed "
                "strict completion in all three fixed small-task layouts under the "
                "stabilized map and label-stable completion contract."
            ),
            "not_supported": (
                "No learning improvement, 150 m whole-scene result, building-interior "
                "coverage, or multi-drone result is claimed."
            ),
        },
    }
    output = output.resolve()
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, nargs=3, required=True)
    parser.add_argument("--new", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.old, args.new, args.output)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "checks": result["checks"],
                "cases": [
                    {
                        "seed": row["seed"],
                        "passed": row["passed"],
                        "old": row["old"]["metrics"],
                        "new": row["new"]["metrics"],
                    }
                    for row in result["cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
