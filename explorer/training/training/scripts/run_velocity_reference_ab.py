#!/usr/bin/env python3
"""Finite paired reference-source experiment, with serial Isaac jobs and review."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
MODES = {"baseline": "frontier_centroid_v1", "region_bearing": "region_bearing_v1"}
PROTOCOL_FILES = ("plan/experiment-protocol.md", "plan/review/method-experiment-traceability.md",
                  "tables/table-schema.md", "figures/data-manifest.md")


def same_state(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_state(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(same_state(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def compare_pair(baseline, candidate, *, full_episode):
    b, c = baseline["metrics"], candidate["metrics"]
    ba, ca = baseline["per_agent_metrics"]["agents"], candidate["per_agent_metrics"]["agents"]
    checks = {
        "obstacle_collisions_do_not_increase": c["obstacle_collision_episodes"] <= b["obstacle_collision_episodes"],
        "peer_collisions_do_not_increase": c["peer_collision_episodes"] <= b["peer_collision_episodes"],
        "out_of_bounds_do_not_increase": sum(c["out_of_bounds_episodes_per_world"]) <= sum(b["out_of_bounds_episodes_per_world"]),
    }
    if full_episode:
        checks.update(
            weakest_agent_forward_positive=min(a["mean_body_vx_mps"] for a in ca) > 0,
            every_agent_slow_reverse_under_20_percent=all(a["slow_reverse_fraction_below_minus_0_005"] < .2 for a in ca),
            mean_responsibility_coverage_improves=c["home_coverage"] > b["home_coverage"],
        )
    else:
        checks.update(
            weakest_agent_forward_not_worse_by_0_02_mps=min(a["mean_body_vx_mps"] for a in ca) >= min(a["mean_body_vx_mps"] for a in ba) - .02,
            coverage_not_worse_by_0_002=c["home_coverage"] >= b["home_coverage"] - .002,
        )
    return {"passed": all(checks.values()), "checks": checks,
            "baseline_metrics": b, "candidate_metrics": c,
            "baseline_per_agent": ba, "candidate_per_agent": ca}


def review(output, source):
    import torch
    from copy import deepcopy
    import yaml

    starts = {name: torch.load(output / name / "train/checkpoint_start.pt", map_location="cpu", weights_only=True) for name in MODES}
    identity = {name: {key: same_state(source[key], checkpoint[key])
                       for key in ("actor", "critic", "optimizer", "update_index", "agent_transitions")}
                for name, checkpoint in starts.items()}
    configs = [deepcopy(yaml.safe_load((output / name / "experiment.yaml").read_text())) for name in MODES]
    for cfg in configs:
        cfg["mapping"].pop("reference_mode")
        cfg["training"].pop("output_dir")
    configs_equal = configs[0] == configs[1]
    summaries = {name: json.loads((output / name / "summary.json").read_text()) for name in MODES}
    reports = {name: {kind: json.loads((output / name / (kind + ".json")).read_text())
                      for kind in ("initial_60s", "trained_60s", "trained_240s", "generalization_60s")}
               for name in MODES}
    main = compare_pair(reports["baseline"]["trained_240s"], reports["region_bearing"]["trained_240s"], full_episode=True)
    generalization = compare_pair(reports["baseline"]["generalization_60s"], reports["region_bearing"]["generalization_60s"], full_episode=False)
    technical = {
        "same_start_actor_critic_adam_counters": all(all(v.values()) for v in identity.values()),
        "configs_identical_except_reference_and_output": configs_equal,
        "branch_pipelines_passed": all(s["technical_pipeline_passed"] and s["source_unchanged"] for s in summaries.values()),
        "evaluations_completed": all(r["passed"] for rs in reports.values() for r in rs.values()),
    }
    fields = ["branch", "reference_mode", "evaluation", "layout_seed", "policy_steps", "agent"]
    fields += [k for k in reports["baseline"]["trained_240s"]["per_agent_metrics"]["agents"][0] if k != "agent"]
    with (output / "per_agent_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, mode in MODES.items():
            for kind, report in reports[name].items():
                for agent in report["per_agent_metrics"]["agents"]:
                    writer.writerow(dict(branch=name, reference_mode=mode, evaluation=kind,
                                         layout_seed=report["layout_seed"], policy_steps=report["steps"], **agent))
    result = dict(technical_checks=technical, technical_passed=all(technical.values()),
                  exact_start_state_verification=identity, primary_240s=main, second_layout_60s=generalization,
                  candidate_for_more_validation=all(technical.values()) and main["passed"] and generalization["passed"],
                  default_changed=False, long_training_started=False,
                  interpretation="One paired training seed. A pass warrants more validation, not convergence or a proven advantage. The rule supplies only a soft region bearing, never a path or local viewpoint.")
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    if not all(technical.values()):
        raise RuntimeError("technical comparison validation failed; inspect comparison.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--num-worlds", type=int, default=48)
    args = parser.parse_args()
    output, checkpoint = args.output_dir.resolve(), args.checkpoint.resolve()
    if args.updates < 1 or args.num_worlds < 1 or not checkpoint.is_file():
        parser.error("positive worlds/updates and an existing source checkpoint are required")
    if (output / "ab_state.json").exists() or any((output / name).exists() for name in MODES):
        parser.error("existing experiment output; choose a new destination")
    if not all((output / name).is_file() for name in PROTOCOL_FILES):
        parser.error("prepare and freeze all four protocol/schema/manifest files first")
    import torch
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if source.get("schema") != "velocity_exploration_v1":
        parser.error("unexpected source checkpoint schema")
    if int(source["config"]["scenario"]["agents_per_world"]) != 3:
        parser.error("this protocol requires a three-agent checkpoint")
    shutil.copy2(Path(__file__).resolve(), output / "coordinator_source.py")
    manifest = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in PROTOCOL_FILES}
    manifest["source_checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (output / "protocol_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    state_path = output / "ab_state.json"
    per_update = args.num_worlds * 3 * 256
    state = dict(status="running", phase="starting", coordinator_pid=os.getpid(),
                 started_at=datetime.now(timezone.utc).isoformat(), jobs=[],
                 source_checkpoint=str(checkpoint), start_update=source["update_index"],
                 start_agent_transitions=source["agent_transitions"], additional_updates_per_policy=args.updates,
                 additional_transitions_per_policy=per_update * args.updates,
                 target_update_per_policy=source["update_index"] + args.updates,
                 target_transitions_per_policy=source["agent_transitions"] + per_update * args.updates,
                 worlds=args.num_worlds, agents_per_world=3, reference_modes=MODES,
                 execution="serial on one GPU; no automatic long training")

    def write_state():
        temp = state_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(state_path)

    def run(name, command):
        log_path = output / (name + ".log")
        with log_path.open("w") as log:
            child = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state.update(phase=name, child_pid=child.pid)
            state["jobs"].append(dict(name=name, pid=child.pid, log=str(log_path), command=[str(c) for c in command]))
            write_state()
            code = child.wait()
        state["jobs"][-1]["exit_code"] = code
        write_state()
        if code:
            raise RuntimeError(f"{name} exited {code}; inspect {log_path}")

    write_state()
    try:
        for name, mode in MODES.items():
            branch = output / name
            command = [sys.executable, ROOT / "training/scripts/run_su17_three_agent_gate.py",
                       "--output-dir", branch, "--resume", checkpoint, "--max-updates", args.updates,
                       "--num-worlds", args.num_worlds, "--reference-mode", mode]
            if name == "region_bearing":
                command.append("--allow-reference-transfer")
            run(name + "_gate", command)
            run(name + "_second_layout", [ROOT / "training/scripts/run_navrl_isaac_python.sh",
                ROOT / "training/scripts/evaluate_velocity_exploration.py", "--config", branch / "experiment.yaml",
                "--isaac-config", branch / "source_snapshot/configs/isaac_single.yaml",
                "--checkpoint", branch / "train/checkpoint_final.pt", "--num-worlds", 8, "--steps", 600,
                "--seed", 0, "--layout-seed", 20261021, "--output", branch / "generalization_60s.json"])
        state.update(phase="reviewing")
        write_state()
        result = review(output, source)
        state.update(status="completed", phase="completed", candidate_for_more_validation=result["candidate_for_more_validation"])
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_state()
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
