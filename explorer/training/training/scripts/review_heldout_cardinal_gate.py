#!/usr/bin/env python3
"""Review the frozen four-direction held-out Isaac evaluation gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import yaml


def load(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_digest(config: dict) -> str:
    scene = {
        "spawn_position_m": config["scene_override"]["spawn_position_m"],
        "obstacles": config["scene_override"]["obstacles"],
    }
    payload = json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def exact_prefix(failed: Path, completed: Path, limit: int = 60) -> dict:
    left = [json.loads(line) for line in failed.read_text().splitlines()]
    right = [json.loads(line) for line in completed.read_text().splitlines()]
    count = min(len(left), len(right), limit)
    keys = ("step", "selection", "transition", "final_position_m", "inside_task")
    mismatches = []
    for index in range(count):
        for key in keys:
            if left[index].get(key) != right[index].get(key):
                mismatches.append({"index": index, "key": key})
                break
    return {
        "failed_prefix_records": len(left),
        "successful_records": len(right),
        "compared_prefix": count,
        "fields": list(keys),
        "exact": not mismatches and count == limit,
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.directory.resolve()
    protocol_path = root / "heldout_eval_protocol.json"
    protocol = load(protocol_path)
    fixed_protocol = load(root / "fixed_eval_protocol.json")
    paired = load(root / "paired_cardinal_review.json")
    source_root = Path(__file__).resolve().parents[2]

    checks = {
        "protocol_schema": protocol.get("schema")
        == "heldout_cardinal_evaluation_protocol_v1",
        "checkpoint_exact": digest(Path(protocol["checkpoint"]))
        == protocol["checkpoint_sha256"],
        "greedy_policy": protocol.get("policy") == "greedy",
        "decision_budget_120": protocol.get("steps") == 120,
        "training_and_heldout_seeds_disjoint": set(protocol["training_layout_seeds"])
        .isdisjoint(protocol["heldout_layout_seeds"]),
        "four_cardinal_cases": [case["region"] for case in protocol["cases"]]
        == ["east_patch", "north_patch", "west_patch", "south_patch"],
    }

    fixed_by_region = {case["region"]: case for case in fixed_protocol["cases"]}
    results = []
    heldout_scene_digests = []
    strict_completions = 0
    for case in protocol["cases"]:
        region = case["region"]
        seed = case["layout_seed"]
        direction = region.removesuffix("_patch")
        directory = root / f"heldout_eval_{direction}_seed{seed}"
        report_path = directory / "report.json"
        report = load(report_path)
        gate = load(directory / "evaluation_gate.json")
        stability = load(directory / "task_classification_stability_audit.json")
        execution = load(directory / "execution.json")
        task_path = Path(case["task_config"])
        task = yaml.safe_load(task_path.read_text())
        fixed_task = yaml.safe_load(Path(fixed_by_region[region]["task_config"]).read_text())
        completion = report["task_completion_checks"][-1]
        summary = report["comparison_summary"]
        runtime_scene = report["config"]["scene"]
        heldout_signature = scene_digest(task)
        training_signature = scene_digest(fixed_task)
        heldout_scene_digests.append(heldout_signature)

        source_relative = task_path.resolve().relative_to(source_root.resolve()).as_posix()
        case_checks = {
            "static_audit": case["static_audit"]["passed"],
            "native_exit_and_shutdown": execution["exit_code"] == 0
            and execution["native_shutdown_returned"]
            and execution["result_passed"],
            "evaluation_audit": gate["passed"]
            and gate["report_sha256"] == digest(report_path),
            "classification_stability": stability["passed"]
            and stability["recorded_completion_also_meets_label_stability"],
            "checkpoint_exact": report["comparison_checkpoint"]["sha256"]
            == protocol["checkpoint_sha256"],
            "frozen_greedy_policy": summary["network_action_mode"] == "greedy"
            and report["comparison_checkpoint"]["train_steps"] == 768,
            "task_config_exact": report["task_config"] == task,
            "task_config_source_hash_exact": report["source_sha256"].get(source_relative)
            == digest(task_path),
            "responsibility_exact": task["region_tasks"]["evaluation_region"] == region,
            "runtime_scene_exact": runtime_scene["obstacles"]
            == task["scene_override"]["obstacles"]
            and runtime_scene["spawn_position_m"]
            == task["scene_override"]["spawn_position_m"],
            "different_from_training_scene": heldout_signature != training_signature,
            "strict_completion": completion["complete"]
            and completion["observed_classified_cells"] == completion["task_cells"] == 500
            and stability["recorded_completion_also_meets_label_stability"],
            "no_safety_override": summary["safety_overrides"] == 0,
        }
        checks.update({f"{direction}_{key}": value for key, value in case_checks.items()})
        strict_completions += int(case_checks["strict_completion"])
        results.append(
            {
                "region": region,
                "layout_seed": seed,
                "directory": str(directory),
                "checks": case_checks,
                "initial_observation_sha256": summary["initial_observation_sha256"],
                "decisions": summary["decisions"],
                "path_length_m": summary["path_length_m"],
                "return_sum": summary["return_sum"],
                "new_sensor_voxels": summary["new_sensor_voxels"],
                "assigned_new_sensor_voxels": summary["assigned_new_sensor_voxels"],
                "planner_rejections": summary["planner_rejections"],
                "safety_overrides": summary["safety_overrides"],
                "stable_seconds": completion["stable_seconds"],
                "minimum_actual_surface_gap_m": report["metrics"][
                    "min_actual_surface_gap_lower_bound_m"
                ],
            }
        )

    checks["heldout_scenes_pairwise_distinct"] = len(set(heldout_scene_digests)) == 4
    checks["minimum_three_strict_completions"] = strict_completions >= 3
    checks["all_four_strict_completions"] = strict_completions == 4
    checks["all_safety_checks_pass"] = all(
        result["safety_overrides"] == 0
        and result["minimum_actual_surface_gap_m"] >= 1.0
        for result in results
    )

    prefix = exact_prefix(
        root / "heldout_eval_north_seed137_storage_failed/comparison_progress.jsonl",
        root / "heldout_eval_north_seed137/comparison_progress.jsonl",
    )
    checks["north_storage_retry_prefix_exact"] = prefix["exact"]

    heldout_aggregate = {
        "strict_completions": strict_completions,
        "mean_decisions": mean(result["decisions"] for result in results),
        "mean_path_length_m": mean(result["path_length_m"] for result in results),
        "mean_return": mean(result["return_sum"] for result in results),
        "mean_new_sensor_voxels": mean(result["new_sensor_voxels"] for result in results),
        "minimum_actual_surface_gap_m": min(
            result["minimum_actual_surface_gap_m"] for result in results
        ),
        "planner_rejections": sum(result["planner_rejections"] for result in results),
        "safety_overrides": sum(result["safety_overrides"] for result in results),
    }
    training_aggregate = paired["aggregate"]["diverse_checkpoint"]
    comparison = {
        "strict_completions": heldout_aggregate["strict_completions"]
        - training_aggregate["strict_completions"],
        "mean_decisions": heldout_aggregate["mean_decisions"]
        - training_aggregate["mean_decisions"],
        "mean_path_length_m": heldout_aggregate["mean_path_length_m"]
        - training_aggregate["mean_path_length_m"],
        "mean_return": heldout_aggregate["mean_return"]
        - training_aggregate["mean_return"],
        "mean_new_sensor_voxels": heldout_aggregate["mean_new_sensor_voxels"]
        - training_aggregate["mean_new_sensor_voxels"],
    }

    result = {
        "schema": "heldout_cardinal_evaluation_review_v1",
        "passed": all(checks.values()),
        "scope": (
            "Frozen greedy evaluation on four unseen obstacle-layout seeds with the same "
            "cardinal responsibilities. This is a bounded single-drone generalization gate, "
            "not a 150 m or multi-drone claim."
        ),
        "checkpoint": protocol["checkpoint"],
        "checkpoint_sha256": protocol["checkpoint_sha256"],
        "checks": checks,
        "cases": results,
        "aggregate": heldout_aggregate,
        "training_layout_reference": training_aggregate,
        "heldout_minus_training_layout": comparison,
        "operational_failures_excluded_from_policy_statistics": [
            {
                "case": "east_seed113_sandbox_no_gpu",
                "sampling_started": False,
                "reason": "restricted sandbox could not enumerate the NVIDIA GPU",
            },
            {
                "case": "north_seed137_storage_enospc",
                "sampling_started": True,
                "last_complete_decision": 60,
                "reason": "evidence write failed with ENOSPC; no complete report",
                "successful_retry_prefix_comparison": prefix,
            },
        ],
        "decision": {
            "heldout_gate_passed": all(checks.values()),
            "retain_checkpoint_for_next_bounded_update": all(checks.values()),
            "next_update_limit_samples": 768,
            "reason": (
                "All four unseen layouts reached strict stable completion with no safety "
                "override. Held-out efficiency is lower than on the training layouts, so "
                "continue only one audited 768-sample distribution update before reevaluation."
            ),
        },
        "legacy_metric_note": (
            "The evaluation audit's outward far_view_min_x field is an older east-specific "
            "display metric and is intentionally excluded from the cardinal completion gate."
        ),
        "limitations": {
            "single_drone_20m_task": True,
            "four_heldout_layouts_only": True,
            "sixteen_drone_swarm_proven": False,
            "assistance_scheduler_proven": False,
            "final_150m_scene_proven": False,
        },
        "protocol_sha256": digest(protocol_path),
        "reviewer_sha256": digest(Path(__file__)),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
