#!/usr/bin/env python3
"""Audit whether full task classification also remains label-stable.

The runtime completion monitor requires every task cell to remain classified.
This independent diagnostic additionally resets its timer when any task cell
changes between FREE and OCCUPIED.  It reads archived real map frames only and
does not change the recorded completion result.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


UNKNOWN = -1


def _task_mask(report: dict) -> np.ndarray:
    map_config = report["task_config"]["map"]
    shape = np.asarray(map_config["shape"], dtype=int)
    grid = np.asarray(report["task_config"]["region_tasks"]["grid_shape"], dtype=int)
    if np.any(shape % grid):
        raise ValueError("task grid must divide map shape")
    ids = np.ravel_multi_index(
        tuple(np.indices(tuple(shape)) // (shape // grid)[:, None, None, None]),
        tuple(grid),
    )
    task_ids = report["assignments"][0]["assignment"]["task_ids"]
    return np.isin(ids, task_ids)


def audit(directory: Path, output: Path) -> dict:
    directory = directory.resolve()
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    frames = report["frames"]
    completion_checks = report["task_completion_checks"]
    if len(frames) != len(completion_checks) + 1:
        raise ValueError("expected one initial frame before completion checks")
    mask = _task_mask(report)
    required = report["task_config"]["task_completion"]["stable_seconds"]
    previous = None
    since = None
    longest = 0.0
    first_complete = None
    changed_while_fully_classified = 0
    frame_hashes = {}
    for index, frame in enumerate(frames):
        path = directory / frame["depth_evidence_path"]
        raw = path.read_bytes()
        frame_hashes[frame["depth_evidence_path"]] = hashlib.sha256(raw).hexdigest()
        with np.load(path) as data:
            state = data["state_after"][mask].copy()
            time_s = float(data["time_s"])
        if index == 0:
            previous = state
            continue
        check = completion_checks[index - 1]
        if abs(time_s - check["time_s"]) > 1e-6:
            raise ValueError("completion and depth frame clocks differ")
        full = bool(np.all(state != UNKNOWN))
        changed = bool(np.any(state != previous))
        if full and bool(check["arrived"]) and changed:
            changed_while_fully_classified += 1
        ready = full and bool(check["arrived"])
        if not ready or changed:
            since = None
        elif since is None:
            since = time_s
        if since is not None:
            stable = time_s - since
            longest = max(longest, stable)
            if stable + 1e-7 >= required and first_complete is None:
                first_complete = time_s
        previous = state
    recorded = report["transitions"][-1]["task_completion"]
    recorded_meets_label_stability = bool(
        not recorded["complete"] or first_complete is not None
    )
    completion_version = report["task_config"]["task_completion"]["version"]
    result = {
        "version": "task_classification_label_stability_audit_v1",
        "scope": __doc__,
        "passed": True,
        "checks": {
            "frame_and_completion_counts_align": True,
            "recorded_final_status_is_internally_consistent": bool(
                recorded["complete"]
                == (recorded["stable_seconds"] + 1e-7 >= required)
            ),
            # V2 explicitly promises that a recorded completion followed a
            # full, unchanged task classification window.  Make this a hard
            # audit condition instead of leaving it as diagnostic metadata.
            "v2_recorded_completion_meets_label_stability": bool(
                completion_version != "observed_task_completion_v2"
                or recorded_meets_label_stability
            ),
        },
        "task_cells": int(mask.sum()),
        "required_stable_seconds": required,
        "recorded_completion": recorded,
        "classification_changes_while_full_and_arrived": changed_while_fully_classified,
        "longest_full_label_unchanged_s": longest,
        "first_full_label_unchanged_completion_time_s": first_complete,
        "recorded_completion_also_meets_label_stability": recorded_meets_label_stability,
        "source_directory": str(directory),
        "source_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "source_frame_sha256": frame_hashes,
    }
    result["passed"] = all(result["checks"].values())
    output = output.resolve()
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.directory, args.output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "passed",
                    "checks",
                    "recorded_completion",
                    "classification_changes_while_full_and_arrived",
                    "longest_full_label_unchanged_s",
                    "first_full_label_unchanged_completion_time_s",
                    "recorded_completion_also_meets_label_stability",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
