#!/usr/bin/env python3
"""Run one frozen checkpoint on the four training and four held-out layouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_logged(command: list[str], log: Path, timeout_s: int) -> int:
    with log.open("w") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            return child.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            child.send_signal(2)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return 124


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-per-case-s", type=int, default=900)
    args = parser.parse_args()

    source = args.source_run.resolve()
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixed = json.loads((source / "fixed_eval_protocol.json").read_text())
    heldout = json.loads((source / "heldout_eval_protocol.json").read_text())
    cases = [("training", case) for case in fixed["cases"]] + [
        ("heldout", case) for case in heldout["cases"]
    ]
    protocol = {
        "schema": "cardinal_checkpoint_eight_layout_gate_v1",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "policy": "greedy",
        "maximum_decisions_per_case": 120,
        "source_run": str(source),
        "fixed_protocol_sha256": sha(source / "fixed_eval_protocol.json"),
        "heldout_protocol_sha256": sha(source / "heldout_eval_protocol.json"),
        "case_order": [
            {"split": split, "region": case["region"], "layout_seed": case["layout_seed"]}
            for split, case in cases
        ],
        "learning_updates_during_gate": 0,
        "driver_sha256": sha(SCRIPT),
    }
    save(output / "protocol.json", protocol)
    status = {
        "schema": "cardinal_checkpoint_eight_layout_gate_status_v1",
        "stage": "running",
        "active_case": None,
        "completed_cases": [],
        "error": None,
    }
    save(output / "status.json", status)

    try:
        for split, case in cases:
            region = case["region"]
            direction = region.removesuffix("_patch")
            seed = case["layout_seed"]
            name = f"{split}_{direction}_seed{seed}"
            directory = output / name
            log = output / f"{name}.log"
            if shutil.disk_usage(output).free < 10 * 1024**3:
                raise RuntimeError("less than 10 GiB free before native evidence run")
            status["active_case"] = name
            save(output / "status.json", status)
            print(f"CARDINAL_GATE_START {name}", flush=True)
            command = [
                str(ROOT / "training/scripts/run_navrl_isaac_python.sh"),
                str(ROOT / "training/scripts/diagnose_isaac_native_planner.py"),
                "--headless",
                "--case",
                "candidate_compare",
                "--comparison-policy",
                "ppo",
                "--config",
                str(ROOT / "configs/exploration_v5_task_completion_isaac.yaml"),
                "--task-config",
                str(Path(case["task_config"]).resolve()),
                "--vehicle-config",
                str(ROOT / "configs/exploration_v3_vehicle.yaml"),
                "--checkpoint",
                str(checkpoint),
                "--record-depth",
                "--output",
                str(directory),
            ]
            started = time.time()
            exit_code = run_logged(command, log, args.timeout_per_case_s)
            shutdown = "ISAAC_NATIVE_SHUTDOWN_RETURNED" in log.read_text(errors="replace")
            execution = {
                "schema": "native_execution_record_v1",
                "exit_code": exit_code,
                "native_shutdown_returned": shutdown,
                "result_passed": exit_code == 0 and shutdown and (directory / "report.json").exists(),
                "wall_s": time.time() - started,
                "log": str(log),
            }
            directory.mkdir(parents=True, exist_ok=True)
            save(directory / "execution.json", execution)
            if not execution["result_passed"]:
                raise RuntimeError(f"{name}: native run failed: {execution}")

            audit_log = output / f"{name}_audit.log"
            audit_exit = run_logged(
                [
                    sys.executable,
                    str(ROOT / "training/scripts/audit_candidate_evaluation.py"),
                    str(directory),
                    "--source-root",
                    str(ROOT),
                    "--checkpoint",
                    str(checkpoint),
                ],
                audit_log,
                300,
            )
            stability_log = output / f"{name}_stability.log"
            stability_exit = run_logged(
                [
                    sys.executable,
                    str(ROOT / "training/scripts/audit_task_classification_stability.py"),
                    str(directory),
                    "--output",
                    str(directory / "task_classification_stability_audit.json"),
                ],
                stability_log,
                300,
            )
            if audit_exit != 0 or stability_exit != 0:
                raise RuntimeError(
                    f"{name}: offline audit failed: evaluation={audit_exit}, stability={stability_exit}"
                )
            report = json.loads((directory / "report.json").read_text())
            gate = json.loads((directory / "evaluation_gate.json").read_text())
            stability = json.loads(
                (directory / "task_classification_stability_audit.json").read_text()
            )
            summary = report["comparison_summary"]
            completion = report["task_completion_checks"][-1]
            row = {
                "name": name,
                "split": split,
                "region": region,
                "layout_seed": seed,
                "directory": str(directory),
                "native_and_audit_passed": execution["result_passed"]
                and gate["passed"]
                and stability["passed"],
                "strict_completion": completion["complete"]
                and stability["recorded_completion_also_meets_label_stability"],
                "decisions": summary["decisions"],
                "path_length_m": summary["path_length_m"],
                "return_sum": summary["return_sum"],
                "new_sensor_voxels": summary["new_sensor_voxels"],
                "assigned_new_sensor_voxels": summary["assigned_new_sensor_voxels"],
                "planner_rejections": summary["planner_rejections"],
                "safety_overrides": summary["safety_overrides"],
                "minimum_actual_surface_gap_m": report["metrics"][
                    "min_actual_surface_gap_lower_bound_m"
                ],
                "report_sha256": sha(directory / "report.json"),
                "evaluation_gate_sha256": sha(directory / "evaluation_gate.json"),
            }
            status["completed_cases"].append(row)
            status["active_case"] = None
            save(output / "status.json", status)
            print(
                "CARDINAL_GATE_DONE "
                + json.dumps(
                    {
                        "name": name,
                        "strict_completion": row["strict_completion"],
                        "decisions": row["decisions"],
                        "path_length_m": row["path_length_m"],
                        "return_sum": row["return_sum"],
                        "planner_rejections": row["planner_rejections"],
                        "safety_overrides": row["safety_overrides"],
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
        status["stage"] = "complete"
        save(output / "status.json", status)
        print("CARDINAL_GATE_COMPLETE", flush=True)
    except BaseException:
        status["stage"] = "failed"
        status["error"] = traceback.format_exc()
        save(output / "status.json", status)
        raise


if __name__ == "__main__":
    main()
