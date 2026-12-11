#!/usr/bin/env python3
"""Compare two checkpoints on both policies' archived cardinal observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from racer_rmappo.candidate_ppo import load_checkpoint  # noqa: E402


INPUTS = ("candidates", "ego", "map_patch", "task_map", "present", "action_mask")


def load(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def action_kind(action: int) -> str:
    if action < 64:
        return "POSE"
    return "CONTINUE" if action == 64 else "WAIT"


def probabilities(model, data, chunk: int = 32) -> tuple[np.ndarray, np.ndarray]:
    result = []
    values = []
    count = len(data["action"])
    with torch.no_grad():
        for start in range(0, count, chunk):
            inputs = {
                key: torch.as_tensor(data[key][start : start + chunk]) for key in INPUTS
            }
            distribution, value = model(inputs)
            result.append(distribution.probs.cpu().numpy())
            values.append(value.cpu().numpy())
    return np.concatenate(result), np.concatenate(values)


def compare_directory(directory: Path, source_policy: str, parent, candidate) -> dict:
    with np.load(directory / "comparison_observations.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    parent_prob, parent_value = probabilities(parent, data)
    candidate_prob, candidate_value = probabilities(candidate, data)
    parent_action = parent_prob.argmax(1)
    candidate_action = candidate_prob.argmax(1)
    saved_action = data["action"].astype(np.int64)
    mask = data["action_mask"].astype(bool)
    valid_counts = mask.sum(1)
    actionable = valid_counts > 1
    eps = np.finfo(np.float32).tiny
    parent_kl = np.sum(
        np.where(parent_prob > 0, parent_prob * (np.log(np.maximum(parent_prob, eps)) - np.log(np.maximum(candidate_prob, eps))), 0),
        axis=1,
    )
    candidate_kl = np.sum(
        np.where(candidate_prob > 0, candidate_prob * (np.log(np.maximum(candidate_prob, eps)) - np.log(np.maximum(parent_prob, eps))), 0),
        axis=1,
    )
    disagreements = np.flatnonzero(parent_action != candidate_action)
    rows = []
    for index in disagreements:
        rows.append(
            {
                "step": int(index),
                "parent_action": int(parent_action[index]),
                "parent_kind": action_kind(int(parent_action[index])),
                "candidate_action": int(candidate_action[index]),
                "candidate_kind": action_kind(int(candidate_action[index])),
                "parent_top_probability": float(parent_prob[index, parent_action[index]]),
                "candidate_top_probability": float(candidate_prob[index, candidate_action[index]]),
                "parent_probability_of_candidate_action": float(parent_prob[index, candidate_action[index]]),
                "candidate_probability_of_parent_action": float(candidate_prob[index, parent_action[index]]),
                "parent_to_candidate_kl": float(parent_kl[index]),
                "valid_actions": int(valid_counts[index]),
            }
        )
    source_actions = parent_action if source_policy == "parent" else candidate_action
    return {
        "directory": str(directory),
        "source_policy": source_policy,
        "states": len(saved_action),
        "actionable_states": int(actionable.sum()),
        "source_actions_exact": bool(np.array_equal(saved_action, source_actions)),
        "greedy_disagreements": len(disagreements),
        "greedy_disagreement_fraction": float(len(disagreements) / max(len(saved_action), 1)),
        "first_disagreement_step": int(disagreements[0]) if len(disagreements) else None,
        "mean_parent_to_candidate_kl": float(parent_kl.mean()),
        "max_parent_to_candidate_kl": float(parent_kl.max(initial=0)),
        "mean_candidate_to_parent_kl": float(candidate_kl.mean()),
        "mean_absolute_value_change": float(np.mean(np.abs(candidate_value - parent_value))),
        "maximum_absolute_value_change": float(np.max(np.abs(candidate_value - parent_value), initial=0)),
        "transitions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--candidate-gate", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    parent_run = args.parent_run.resolve()
    candidate_gate = args.candidate_gate.resolve()
    parent_checkpoint = args.parent_checkpoint.resolve()
    candidate_checkpoint = args.candidate_checkpoint.resolve()
    paired = load(parent_run / "paired_cardinal_review.json")
    heldout = load(parent_run / "heldout_cardinal_review.json")
    status = load(candidate_gate / "status.json")
    parent, parent_meta = load_checkpoint(parent_checkpoint)
    candidate, candidate_meta = load_checkpoint(candidate_checkpoint)
    parent.eval()
    candidate.eval()
    torch.set_num_threads(2)

    parent_dirs = {}
    for case in paired["cases"]:
        parent_dirs[("training", case["region"])] = Path(
            case["diverse_checkpoint"]["directory"]
        )
    for case in heldout["cases"]:
        parent_dirs[("heldout", case["region"])] = Path(case["directory"])
    candidate_dirs = {
        (case["split"], case["region"]): Path(case["directory"])
        for case in status["completed_cases"]
    }
    if set(parent_dirs) != set(candidate_dirs):
        raise ValueError("parent and candidate cardinal cases differ")

    comparisons = []
    for key in sorted(parent_dirs):
        for source_policy, directory in (
            ("parent", parent_dirs[key]),
            ("candidate", candidate_dirs[key]),
        ):
            row = compare_directory(directory, source_policy, parent, candidate)
            row.update(split=key[0], region=key[1])
            comparisons.append(row)

    checks = {
        "same_policy_schema": parent_meta["schema"] == candidate_meta["schema"],
        "same_model_config": parent_meta["model_config"] == candidate_meta["model_config"],
        "parent_checkpoint_768_steps": parent_meta["train_steps"] == 768,
        "candidate_checkpoint_1536_steps": candidate_meta["train_steps"] == 1536,
        "all_source_actions_replayed_exactly": all(
            row["source_actions_exact"] for row in comparisons
        ),
        "all_sixteen_archives_present": len(comparisons) == 16,
    }
    by_split_region = {}
    for split in ("training", "heldout"):
        for region in ("east_patch", "north_patch", "west_patch", "south_patch"):
            rows = [
                row
                for row in comparisons
                if row["split"] == split and row["region"] == region
            ]
            by_split_region[f"{split}_{region}"] = {
                "parent_trajectory_states": rows[0]["states"],
                "candidate_trajectory_states": rows[1]["states"],
                "parent_trajectory_greedy_disagreements": rows[0]["greedy_disagreements"],
                "candidate_trajectory_greedy_disagreements": rows[1]["greedy_disagreements"],
                "parent_trajectory_first_disagreement_step": rows[0]["first_disagreement_step"],
                "candidate_trajectory_first_disagreement_step": rows[1]["first_disagreement_step"],
                "parent_trajectory_mean_kl": rows[0]["mean_parent_to_candidate_kl"],
                "candidate_trajectory_mean_kl": rows[1]["mean_parent_to_candidate_kl"],
            }

    result = {
        "schema": "cardinal_bidirectional_policy_drift_v1",
        "passed": all(checks.values()),
        "scope": (
            "Off-policy diagnostic on archived observations from both closed-loop policies; "
            "no environment step, reward change or new training."
        ),
        "parent_checkpoint": str(parent_checkpoint),
        "parent_checkpoint_sha256": sha(parent_checkpoint),
        "candidate_checkpoint": str(candidate_checkpoint),
        "candidate_checkpoint_sha256": sha(candidate_checkpoint),
        "checks": checks,
        "summary": by_split_region,
        "comparisons": comparisons,
        "interpretation_limit": (
            "Action disagreement can identify where closed-loop trajectories begin to differ, "
            "but it does not by itself prove which gradient sample caused the update."
        ),
        "analyzer_sha256": sha(Path(__file__)),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
