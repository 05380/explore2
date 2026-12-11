#!/usr/bin/env python3
"""Reduce completed SU17 controller A/B probes and export a comparison figure."""
import argparse
from copy import deepcopy
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    runs = {name: json.loads((root/name/"report.json").read_text()) for name in ("baseline","candidate")}
    import yaml
    configs = {name: yaml.safe_load((root/name/"config.yaml").read_text()) for name in runs}
    remainder = deepcopy(configs)
    for cfg in remainder.values():
        cfg["drone"].pop("yaw_control")
    base, new = runs["baseline"], runs["candidate"]
    before = base["metrics"]["yaw"]["agents"]
    after = new["metrics"]["yaw"]["agents"]
    checks = {
        "both_probes_completed": base["completed"] and new["completed"],
        "candidate_control_gates_pass": new["passed"],
        "only_yaw_configuration_changed": remainder["baseline"] == remainder["candidate"],
        "same_implementation_hashes": base["flight_model"]["implementation_sha256"] == new["flight_model"]["implementation_sha256"],
        "yaw_response_improves_for_every_agent": all(
            n[key] is not None and b[key] is not None and n[key] < b[key]
            for b,n in zip(before,after) for key in ("positive_t90_s","reverse_t90_s","stop_settle_s")),
        "linear_speed_peak_regression_under_0_02mps": new["metrics"]["linear"]["max_actual_speed_mps"] <= base["metrics"]["linear"]["max_actual_speed_mps"] + .02,
        "linear_rmse_regression_under_0_01mps": new["metrics"]["linear"]["velocity_tracking_rmse_mps"] <= base["metrics"]["linear"]["velocity_tracking_rmse_mps"] + .01,
    }
    summary = {"passed":all(checks.values()), "checks":checks,
               "interpretation":"Flight-control evidence only; no trained exploration policy was evaluated.",
               "actual_speed_hard_limit_verified":all(r["metrics"]["linear"]["max_actual_speed_mps"] <= 2. for r in runs.values()),
               "variants": {name:{"yaw":r["metrics"]["yaw"],"combined":r["metrics"]["combined"],"linear":r["metrics"]["linear"]} for name,r in runs.items()}}
    (root/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    traces = {name:json.loads((root/name/"trace.json").read_text()) for name in runs}
    fig,axes = plt.subplots(3,2,figsize=(12,9), constrained_layout=True)
    colors = {"baseline":"#8b8c89","candidate":"#0077b6"}
    for agent in range(3):
        for name,rows in traces.items():
            yaw = [r for r in rows if r["group"] == "yaw"]
            t = np.arange(1,len(yaw)+1)*.1
            axes[agent,0].plot(t,[r["yaw_rate"][0][agent] for r in yaw],label=name,color=colors[name],lw=1.5)
            linear = [r for r in rows if r["group"] == "linear"]
            axes[agent,1].plot(np.arange(1,len(linear)+1)*.1,
                               [r["state"][0][agent][7] for r in linear],label=name,color=colors[name],lw=1.5)
        axes[agent,0].plot(t,[r["command"][0][agent][3] for r in yaw],"--",color="#d97706",lw=1,label="requested")
        axes[agent,1].plot(np.arange(1,len(linear)+1)*.1,[r["applied_world_velocity"][0][agent][0] for r in linear],
                           "--",color="#d97706",lw=1,label="slewed reference")
        axes[agent,0].set_ylabel(f"Drone {agent}: yaw rate (rad/s)")
        axes[agent,1].set_ylabel(f"Drone {agent}: world vx (m/s)")
        for ax in axes[agent]:
            ax.grid(alpha=.2)
            ax.set_xlabel("Simulated time (s)")
    axes[0,0].set_title("Yaw steps, reversal and stop (world 0)")
    axes[0,1].set_title("Translation regression (world 0)")
    axes[0,0].legend(fontsize=8)
    axes[0,1].legend(fontsize=8)
    fig.savefig(root/"control_comparison.png",dpi=160)
    plt.close(fig)
    print(json.dumps({"passed":summary["passed"],"checks":checks,
                      "actual_speed_hard_limit_verified":summary["actual_speed_hard_limit_verified"]},indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
