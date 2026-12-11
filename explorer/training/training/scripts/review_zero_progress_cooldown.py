#!/usr/bin/env python3
"""Review the native closed-loop effect of repeated zero-progress cooldown.

The review uses a selected working policy as a no-op regression case and a
known looping policy as a failure control.  It does not promote either
checkpoint or claim task, learning, or swarm success.
"""

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(directory: Path) -> dict:
    report_path = directory / "report.json"
    summary_path = directory / "comparison_summary.json"
    gate_path = directory / "evaluation_gate.json"
    retry_path = directory / "view_retry_audit.json"
    report = json.loads(report_path.read_text())
    return {
        "directory": str(directory),
        "report": report,
        "summary": json.loads(summary_path.read_text()),
        "gate": json.loads(gate_path.read_text()),
        "retry": json.loads(retry_path.read_text()) if retry_path.exists() else None,
        "report_sha256": _sha256(report_path),
        "gate_sha256": _sha256(gate_path),
        "retry_sha256": _sha256(retry_path) if retry_path.exists() else None,
    }


def _completion(run: dict) -> dict:
    return run["report"]["transitions"][-1]["task_completion"]


def _metric_view(run: dict) -> dict:
    summary = run["summary"]
    completion = _completion(run)
    return {
        key: summary[key]
        for key in (
            "path_length_m",
            "max_excursion_m",
            "new_sensor_voxels",
            "assigned_new_sensor_voxels",
            "completed_goals",
            "return_sum",
            "entered_task",
            "first_task_entry_s",
            "pose_decisions",
            "wait_decisions",
            "planner_rejections",
            "safety_overrides",
        )
    } | {
        "observed_classified_cells": completion["observed_classified_cells"],
        "task_cells": completion["task_cells"],
        "strict_complete": completion["complete"],
    }


def _same_decision_prefix(left: dict, right: dict, end: int) -> bool:
    left_decisions = left["report"]["decisions"]
    right_decisions = right["report"]["decisions"]
    if end > len(left_decisions) or end > len(right_decisions):
        return False
    return all(
        left_decisions[index]["selected_index"]
        == right_decisions[index]["selected_index"]
        and left_decisions[index]["action_mask"]
        == right_decisions[index]["action_mask"]
        for index in range(end)
    )


def review(
    working_original: Path,
    working_cooldown: Path,
    failure_original: Path,
    failure_cooldown: Path,
    output: Path,
) -> dict:
    runs = {
        "working_original": _load(working_original.resolve()),
        "working_cooldown": _load(working_cooldown.resolve()),
        "failure_original": _load(failure_original.resolve()),
        "failure_cooldown": _load(failure_cooldown.resolve()),
    }
    wo, wc = runs["working_original"], runs["working_cooldown"]
    fo, fc = runs["failure_original"], runs["failure_cooldown"]

    working_metrics_equal = _metric_view(wo) == _metric_view(wc)
    working_decisions_equal = _same_decision_prefix(
        wo, wc, len(wo["report"]["decisions"])
    )

    changed = [
        index
        for index, observation in enumerate(fc["report"]["region_observations"])
        if observation.get("valid_pose_actions_before_retry")
        != observation["valid_pose_actions"]
    ]
    first_changed = changed[0] if changed else None
    first_block = None
    causal_first_block = False
    if first_changed is not None:
        old_decision = fo["report"]["decisions"][first_changed]
        new_decision = fc["report"]["decisions"][first_changed]
        blocked_indices = [
            index
            for index, (before, after) in enumerate(
                zip(old_decision["action_mask"], new_decision["action_mask"])
            )
            if before and not after
        ]
        causal_first_block = (
            _same_decision_prefix(fo, fc, first_changed)
            and old_decision["selected_index"] in blocked_indices
            and new_decision["selected_index"] not in blocked_indices
            and new_decision["action_mask"][new_decision["selected_index"]]
            and not new_decision["heuristic_fallback"]
        )
        first_block = {
            "decision_index": first_changed,
            "time_s": new_decision["time_s"],
            "blocked_pose_indices": blocked_indices,
            "original_selected_index": old_decision["selected_index"],
            "cooldown_selected_index": new_decision["selected_index"],
            "cooldown_selected_by_ppo": not new_decision["heuristic_fallback"],
            "identical_actions_and_masks_before_this_decision": _same_decision_prefix(
                fo, fc, first_changed
            ),
        }

    working_retry = wc["retry"] or {}
    failure_retry = fc["retry"] or {}
    checks = {
        "all_native_reports_pass": all(run["report"]["passed"] for run in runs.values()),
        "all_evaluation_audits_pass": all(run["gate"]["passed"] for run in runs.values()),
        "working_checkpoint_unchanged": wo["report"]["comparison_checkpoint"]
        == wc["report"]["comparison_checkpoint"],
        "working_initial_observation_unchanged": wo["summary"]["initial_observation_sha256"]
        == wc["summary"]["initial_observation_sha256"],
        "working_policy_metrics_exact": working_metrics_equal,
        "working_policy_decisions_exact": working_decisions_equal,
        "working_policy_cooldown_is_noop": working_retry.get(
            "decisions_with_blocked_retries"
        )
        == 0,
        "working_policy_retry_audit_pass": working_retry.get("passed") is True,
        "failure_checkpoint_unchanged": fo["report"]["comparison_checkpoint"]
        == fc["report"]["comparison_checkpoint"],
        "failure_initial_observation_unchanged": fo["summary"]["initial_observation_sha256"]
        == fc["summary"]["initial_observation_sha256"],
        "failure_policy_retry_audit_pass": failure_retry.get("passed") is True,
        "failure_policy_cooldown_triggered": failure_retry.get(
            "decisions_with_blocked_retries", 0
        )
        > 0,
        "first_behavior_change_is_causal_block": causal_first_block,
        "failure_control_path_extended": fc["summary"]["path_length_m"]
        > fo["summary"]["path_length_m"],
        "failure_control_information_increased": fc["summary"]["new_sensor_voxels"]
        > fo["summary"]["new_sensor_voxels"],
        "failure_control_task_classification_increased": _completion(fc)[
            "observed_classified_cells"
        ]
        > _completion(fo)["observed_classified_cells"],
        "failure_control_no_planner_or_safety_failure": fc["summary"][
            "planner_rejections"
        ]
        == 0
        and fc["summary"]["safety_overrides"] == 0,
    }
    result = {
        "version": "repeated_zero_progress_cooldown_native_review_v1",
        "scope": (
            "Single-seed native closed-loop regression and known-loop failure control. "
            "This establishes interface behavior, not learning, strict region completion, "
            "generalization, or swarm success."
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "configuration": {
            "version": "repeated_zero_progress_cooldown_v2",
            "cooldown_s": 30.0,
            "position_radius_m": 0.25,
            "yaw_radius_rad": 0.2,
            "repeat_count": 2,
            "lookback_s": 30.0,
            "decision_hz": 1.0,
        },
        "working_policy_noop_regression": {
            "original": _metric_view(wo),
            "cooldown": _metric_view(wc),
            "decisions_with_blocked_retries": working_retry.get(
                "decisions_with_blocked_retries"
            ),
            "blocked_pose_slots": working_retry.get("blocked_pose_slots"),
        },
        "known_loop_failure_control": {
            "original": _metric_view(fo),
            "cooldown": _metric_view(fc),
            "decisions_with_blocked_retries": failure_retry.get(
                "decisions_with_blocked_retries"
            ),
            "blocked_pose_slots": failure_retry.get("blocked_pose_slots"),
            "first_block": first_block,
        },
        "interpretation": {
            "supported": (
                "The cooldown leaves the selected epoch-4 behavior unchanged and interrupts "
                "the known epoch-6 repeated zero-progress choice without action substitution."
            ),
            "remaining": (
                "Neither run demonstrates strict 500/500 stable task completion. Candidate "
                "quality and stable observation remain separate work items."
            ),
        },
        "evidence": {
            name: {
                key: run[key]
                for key in (
                    "directory",
                    "report_sha256",
                    "gate_sha256",
                    "retry_sha256",
                )
            }
            for name, run in runs.items()
        },
    }
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-original", type=Path, required=True)
    parser.add_argument("--working-cooldown", type=Path, required=True)
    parser.add_argument("--failure-original", type=Path, required=True)
    parser.add_argument("--failure-cooldown", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(
        args.working_original,
        args.working_cooldown,
        args.failure_original,
        args.failure_cooldown,
        args.output,
    )
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, indent=2))


if __name__ == "__main__":
    main()
