#!/usr/bin/env python3
"""Finite full-scene SU17 PPO gate with automatic evaluation and plots."""
from __future__ import annotations

import argparse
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
WRAPPER = ROOT / "training/scripts/run_navrl_isaac_python.sh"
PLOT_PYTHON = Path("/home/lww4090/anaconda3/bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-worlds", type=int, default=48)
    parser.add_argument("--max-updates", type=int, default=12)
    parser.add_argument("--resume", type=Path,
                        help="resume the optimizer and policy for this many additional updates")
    parser.add_argument("--reference-mode", choices=("frontier_centroid_v1", "region_bearing_v1"),
                        default="frontier_centroid_v1")
    parser.add_argument("--allow-reference-transfer", action="store_true")
    args = parser.parse_args()
    if args.num_worlds < 1 or args.max_updates < 1:
        parser.error("worlds and updates must be positive")
    if args.resume is not None:
        args.resume=args.resume.expanduser().resolve()
        if not args.resume.is_file():
            parser.error("resume checkpoint missing")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "pipeline_state.json"
    if state_path.exists():
        parser.error("pipeline output already exists")
    import yaml
    sys.path.insert(0,str(ROOT/"training"))
    from racer_rmappo.velocity_exploration_contract import validate_velocity_exploration_config
    cfg = yaml.safe_load((ROOT/"configs/exploration_velocity_three_agent_obstacle_margin_long.yaml").read_text())
    cfg["ppo"].update(learning_rate=.0002, learning_rate_schedule="linear")
    cfg["mapping"]["reference_mode"] = args.reference_mode
    cfg["training"].update(total_agent_transitions=3000000, checkpoint_interval_updates=4,
                           output_dir=str(output/"train"))
    cfg["parallelism"]["initial_worlds"] = args.num_worlds
    cfg["parallelism"]["benchmark_world_counts"] = sorted(set(cfg["parallelism"]["benchmark_world_counts"]+[args.num_worlds]))
    validate_velocity_exploration_config(cfg)
    config = output/"experiment.yaml"
    config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    # Archive code/config evidence without dependency binaries or old results.
    source = output/"source_snapshot"
    files = list((ROOT/"training/racer_rmappo").rglob("*.py"))
    files += list((ROOT/"training/racer_rmappo/su17").glob("*.yaml"))
    files += [ROOT/"training/racer_rmappo/su17/SOURCE.json", WRAPPER,
              ROOT/"training/scripts/train_velocity_exploration.py",Path(__file__).resolve(),
              ROOT/"training/scripts/evaluate_velocity_exploration.py",
              ROOT/"training/scripts/plot_velocity_exploration_training.py",
              ROOT/"training/scripts/plot_velocity_reward_breakdown.py",
              ROOT/"training/scripts/plot_velocity_coverage.py"]
    files += [ROOT/"configs"/name for name in ("isaac_single.yaml","planned_site_preview.yaml","exploration_v3_vehicle.yaml")]
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = source/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output/"source_manifest.json").write_text(json.dumps(hashes,indent=2)+"\n")
    state = dict(status="running", phase="starting", coordinator_pid=os.getpid(),
                 started_at=datetime.now(timezone.utc).isoformat(), output=str(output),
                 planned_updates=args.max_updates, worlds=args.num_worlds, agents_per_world=3,
                 planned_agent_transitions=args.num_worlds*3*cfg["ppo"]["num_steps"]*args.max_updates,
                 resume_checkpoint=str(args.resume) if args.resume else None,
                 reference_mode=args.reference_mode,
                 train_layout_seed=20261017, eval_layout_seed=20261020, jobs=[])

    def write_state():
        temporary=state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state,indent=2)+"\n")
        temporary.replace(state_path)

    def run(name, command):
        state.update(phase=name, updated_at=datetime.now(timezone.utc).isoformat())
        log_path=output/(name+".log")
        with log_path.open("w") as log:
            child=subprocess.Popen([str(x) for x in command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state["child_pid"]=child.pid
            state["jobs"].append(dict(name=name,command=[str(x) for x in command],pid=child.pid,log=str(log_path)))
            write_state()
            code=child.wait()
        state["jobs"][-1]["exit_code"]=code
        write_state()
        if code:
            raise RuntimeError(f"{name} exited {code}; see {log_path}")

    write_state()
    try:
        training_command=[WRAPPER,ROOT/"training/scripts/train_velocity_exploration.py","--config",config,
                        "--num-worlds",args.num_worlds,"--max-updates",args.max_updates,
                        "--layout-seed",20261017,"--output-dir",output/"train","--record-diagnostics"]
        if args.resume is not None:
            training_command += ["--resume",args.resume]
        if args.allow_reference_transfer:
            training_command += ["--allow-reference-transfer"]
        run("training",training_command)
        # This is a controlled 10--20-update gate, never an automatic long run.
        evaluations=[]
        for name,checkpoint,steps in (("initial_60s","checkpoint_start.pt",600),
                                      ("trained_60s","checkpoint_final.pt",600),
                                      ("trained_240s","checkpoint_final.pt",2400)):
            path=output/(name+".json")
            run(name,[WRAPPER,ROOT/"training/scripts/evaluate_velocity_exploration.py","--config",config,
                      "--isaac-config",source/"configs/isaac_single.yaml","--checkpoint",output/"train"/checkpoint,
                      "--num-worlds",8,"--steps",steps,"--seed",0,"--layout-seed",20261020,"--output",path])
            evaluations.append(path)
        os.environ.setdefault("MPLCONFIGDIR","/tmp/racer_su17_gate_mpl")
        run("training_plot",[PLOT_PYTHON,ROOT/"training/scripts/plot_velocity_exploration_training.py",
                             output/"train/metrics.jsonl","--output",output/"figures/training.png"])
        run("reward_breakdown",[PLOT_PYTHON,ROOT/"training/scripts/plot_velocity_reward_breakdown.py",
                                output/"train/metrics.jsonl","--output",output/"figures/reward_breakdown.png"])
        run("coverage_plots",[PLOT_PYTHON,ROOT/"training/scripts/plot_velocity_coverage.py",*evaluations,
                              "--output-dir",output/"figures"])
        start=json.loads(evaluations[0].read_text())["metrics"]
        end=json.loads(evaluations[1].read_text())["metrics"]
        full=json.loads(evaluations[2].read_text())["metrics"]
        behavior={"positive_forward_velocity":end["mean_body_vx_mps"]>0,
                  "reverse_fraction_under_half":end["measured_reverse_fraction"]<.5,
                  "mean_radius_increased":end["radius"]>start["radius"],
                  "coverage_increased":end["home_coverage"]>start["home_coverage"],
                  "no_peer_collision_in_60s":end["peer_collision_episodes"]==0,
                  "no_obstacle_collision_in_60s":end["obstacle_collision_episodes"]==0}
        unchanged=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in hashes.items())
        summary=dict(technical_pipeline_passed=True, source_unchanged=unchanged,
                     behavior_checks=behavior, behavior_gate_passed=all(behavior.values()),
                     baseline_60s=start,trained_60s=end,trained_240s=full,
                     full_episode_safety_checks={
                         "no_obstacle_collision":full["obstacle_collision_episodes"]==0,
                         "no_peer_collision":full["peer_collision_episodes"]==0,
                         "no_out_of_bounds":sum(full["out_of_bounds_episodes_per_world"])==0},
                     interpretation="One training seed and one held-out layout pool. Basic 60 s comparisons do not certify balanced exploration, full-episode safety or convergence.")
        (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        state.update(status="completed",phase="completed",behavior_gate_passed=summary["behavior_gate_passed"],
                     source_unchanged=unchanged)
    except BaseException:
        state.update(status="failed",error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state["finished_at"]=datetime.now(timezone.utc).isoformat()
        write_state()
    return 0 if state["status"]=="completed" else 1


if __name__=="__main__":
    raise SystemExit(main())
