#!/usr/bin/env python3
"""Replay archived Isaac depth and compare task-map classification hysteresis.

This is an offline map-semantics diagnostic.  It does not modify the archived
map, policy, reward, trajectory, or completion result and makes no
counterfactual flight-safety claim.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from racer_rmappo.exploration_mapping import (  # noqa: E402
    FREE,
    OCCUPIED,
    UNKNOWN,
    FrameStamp,
    MapSpec,
    ObservedVoxelMap,
)


def _task_mask(report: dict, spec: MapSpec) -> np.ndarray:
    grid = np.asarray(report["task_config"]["region_tasks"]["grid_shape"], dtype=int)
    shape = np.asarray(spec.shape, dtype=int)
    if np.any(shape % grid):
        raise ValueError("task grid must divide map shape")
    assignment = report["assignments"][0]["assignment"]
    ids = np.ravel_multi_index(
        tuple(np.indices(spec.shape) // (shape // grid)[:, None, None, None]),
        tuple(grid),
    )
    return np.isin(ids, assignment["task_ids"])


def _update_hysteresis(
    previous: np.ndarray,
    mapper: ObservedVoxelMap,
    *,
    occupied_enter: float,
    free_enter: float,
    occupied_to_free: float,
    free_to_occupied: float,
) -> np.ndarray:
    state = previous.copy()
    unseen = ~mapper.sensor_seen & ~mapper.trusted_launch
    state[unseen] = UNKNOWN
    state[mapper.trusted_launch & ~mapper.sensor_seen] = FREE

    unknown = mapper.sensor_seen & (previous == UNKNOWN)
    state[unknown & (mapper.log_odds <= free_enter)] = FREE
    state[unknown & (mapper.log_odds >= occupied_enter)] = OCCUPIED

    was_free = mapper.sensor_seen & (previous == FREE)
    state[was_free] = FREE
    state[was_free & (mapper.log_odds >= free_to_occupied)] = OCCUPIED

    was_occupied = mapper.sensor_seen & (previous == OCCUPIED)
    state[was_occupied] = OCCUPIED
    state[was_occupied & (mapper.log_odds <= occupied_to_free)] = FREE
    return state


def _summarize_variant(rows: list[dict], total: int) -> dict:
    since = None
    unchanged_since = None
    longest = 0.0
    longest_unchanged = 0.0
    completed_at = None
    unchanged_completed_at = None
    previous_state = None
    task_state_switches = 0
    task_unknown_regressions = 0
    for row in rows:
        ready = row["arrived"] and row["fresh"] and row["classified_cells"] == total
        if ready and since is None:
            since = row["time_s"]
        elif not ready:
            since = None
        if since is not None:
            duration = row["time_s"] - since
            longest = max(longest, duration)
            if duration + 1e-7 >= 2.0 and completed_at is None:
                completed_at = row["time_s"]
        state = row["task_state"]
        if previous_state is not None:
            changed = bool(np.any(state != previous_state))
            task_state_switches += int(
                np.count_nonzero(
                    (state != previous_state)
                    & (state != UNKNOWN)
                    & (previous_state != UNKNOWN)
                )
            )
            task_unknown_regressions += int(
                np.count_nonzero((state == UNKNOWN) & (previous_state != UNKNOWN))
            )
            if not ready or changed:
                unchanged_since = None
            elif unchanged_since is None:
                unchanged_since = row["time_s"]
            if unchanged_since is not None:
                unchanged_duration = row["time_s"] - unchanged_since
                longest_unchanged = max(longest_unchanged, unchanged_duration)
                if (
                    unchanged_duration + 1e-7 >= 2.0
                    and unchanged_completed_at is None
                ):
                    unchanged_completed_at = row["time_s"]
        previous_state = state
    final = rows[-1]
    return {
        "maximum_classified_cells": max(row["classified_cells"] for row in rows),
        "frames_with_all_cells_classified": sum(
            row["classified_cells"] == total for row in rows
        ),
        "longest_arrived_fresh_full_classification_s": longest,
        "would_meet_two_second_completion_at_s": completed_at,
        "longest_arrived_fresh_full_unchanged_s": longest_unchanged,
        "would_meet_two_second_full_unchanged_at_s": unchanged_completed_at,
        "final_classified_cells": final["classified_cells"],
        "final_free_cells": final["free_cells"],
        "final_occupied_cells": final["occupied_cells"],
        "task_nonunknown_state_switches": task_state_switches,
        "task_classified_to_unknown_regressions": task_unknown_regressions,
    }


def replay(directory: Path) -> dict:
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    camera = report["config"]["camera"]
    task = report["task_config"]
    map_config = task["map"]
    sensor = task["sensor"]
    spec = MapSpec(
        tuple(map_config["origin"]),
        tuple(map_config["shape"]),
        map_config["resolution"],
        map_config["frame_id"],
    )
    episode_id = report["frames"][0]["stamp"]["episode_id"]
    mapper = ObservedVoxelMap(spec, episode_id)
    mapper.add_surveyed_launch_box(
        map_config["surveyed_launch_min_m"], map_config["surveyed_launch_max_m"]
    )
    mask = _task_mask(report, spec)
    checks = report["task_completion_checks"]
    if len(checks) + 1 != len(report["frames"]):
        raise ValueError("expected one initial frame before completion checks")

    definitions = {
        "current_log_odds": None,
        "direct_hysteresis": {
            "occupied_enter": 0.6,
            "free_enter": -0.2,
            "occupied_to_free": -0.2,
            "free_to_occupied": 0.6,
        },
        "margin_hysteresis": {
            "occupied_enter": 0.6,
            "free_enter": -0.2,
            "occupied_to_free": -0.8,
            "free_to_occupied": 1.2,
        },
    }
    states = {
        name: np.full(spec.shape, UNKNOWN, dtype=np.int8)
        for name in definitions
        if name != "current_log_odds"
    }
    rows = {name: [] for name in definitions}
    exact_replay = True
    for frame_index, frame in enumerate(report["frames"]):
        stamp = FrameStamp(**frame["stamp"])
        with np.load(directory / frame["depth_evidence_path"]) as evidence:
            result = mapper.fuse(
                evidence["depth"],
                evidence["position"],
                evidence["orientation_wxyz"],
                camera,
                stamp,
                kind=sensor["kind"],
                stride=sensor["pixel_stride"],
            )
            current = mapper.snapshot().state
            exact_replay &= np.array_equal(current, evidence["state_after"])
        completion = checks[frame_index - 1] if frame_index else None
        if completion is not None and abs(completion["time_s"] - stamp.time_s) > 1e-6:
            raise ValueError("frame and completion clocks differ")
        arrived = bool(completion and completion["arrived"])
        fresh = bool(result.accepted and result.valid_rays > 0)
        variant_states = {"current_log_odds": current}
        for name, parameters in definitions.items():
            if parameters is None:
                continue
            states[name] = _update_hysteresis(states[name], mapper, **parameters)
            variant_states[name] = states[name]
        for name, state in variant_states.items():
            task_state = state[mask].copy()
            task_state.setflags(write=False)
            rows[name].append(
                {
                    "time_s": stamp.time_s,
                    "arrived": arrived,
                    "fresh": fresh,
                    "classified_cells": int(np.count_nonzero(task_state != UNKNOWN)),
                    "free_cells": int(np.count_nonzero(task_state == FREE)),
                    "occupied_cells": int(np.count_nonzero(task_state == OCCUPIED)),
                    "task_state": task_state,
                }
            )
    total = int(mask.sum())
    return {
        "directory": str(directory.resolve()),
        "report_sha256": _sha256(report_path),
        "initial_observation_sha256": report["comparison_summary"][
            "initial_observation_sha256"
        ],
        "frames": len(report["frames"]),
        "task_cells": total,
        "exact_current_map_replay": bool(exact_replay),
        "variants": {
            name: _summarize_variant(variant_rows, total)
            for name, variant_rows in rows.items()
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review(directories: list[Path], output: Path) -> dict:
    cases = [replay(directory.resolve()) for directory in directories]
    checks = {
        "all_current_maps_replay_exactly": all(
            case["exact_current_map_replay"] for case in cases
        ),
        "all_current_results_remain_strictly_incomplete": all(
            case["variants"]["current_log_odds"][
                "would_meet_two_second_completion_at_s"
            ]
            is None
            for case in cases
        ),
        "direct_hysteresis_eliminates_unknown_regression": all(
            case["variants"]["direct_hysteresis"][
                "task_classified_to_unknown_regressions"
            ]
            == 0
            for case in cases
        ),
        "margin_hysteresis_eliminates_unknown_regression": all(
            case["variants"]["margin_hysteresis"][
                "task_classified_to_unknown_regressions"
            ]
            == 0
            for case in cases
        ),
    }
    result = {
        "version": "task_classification_hysteresis_offline_review_v1",
        "scope": __doc__,
        "passed": all(checks.values()),
        "checks": checks,
        "cases": cases,
        "interpretation_limits": {
            "archived_results_changed": False,
            "policy_or_trajectory_reexecuted": False,
            "safe_planning_with_hysteresis_proven": False,
            "recommended_next_step": (
                "Choose the least permissive hysteresis supported by this replay, then run "
                "an Isaac shadow-map comparison before allowing it to drive planning or completion."
            ),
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
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.directories, args.output)
    print(
        json.dumps(
            {"passed": result["passed"], "checks": result["checks"], "cases": result["cases"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
