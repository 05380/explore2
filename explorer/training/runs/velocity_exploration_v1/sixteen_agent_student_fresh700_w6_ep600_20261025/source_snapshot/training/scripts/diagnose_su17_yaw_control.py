#!/usr/bin/env python3
"""Isaac 2023.1 SU17 baseline/candidate yaw and translation A/B probe.

Each process runs two independent worlds with three drones. No policy, depth
sensor or planner participates: this isolates the flight controller.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))


def reduce_trace(rows):
    import numpy as np
    reports = {}
    for group in ("yaw", "combined", "linear"):
        subset = [row for row in rows if row["group"] == group]
        state = np.asarray([r["state"] for r in subset])
        cmd = np.asarray([r["command"] for r in subset])
        yaw_rate = np.asarray([r["yaw_rate"] for r in subset])
        report = {
            "max_actual_speed_mps": float(np.linalg.norm(state[..., 7:10], axis=-1).max()),
            "actual_speed_over_2_mps_fraction": float((np.linalg.norm(state[..., 7:10], axis=-1) > 2.001).mean()),
            "max_altitude_error_m": float(np.abs(state[..., 2] - 2.5).max()),
            "max_heading_error_deg": float(np.rad2deg(np.abs([r["heading_error"] for r in subset])).max()),
            "rotor_saturation_fraction": float(np.asarray([r["rotor_saturated"] for r in subset]).mean()),
        }
        if group == "yaw":
            report["max_position_drift_m"] = float(np.linalg.norm(state[..., :3] - state[0, ..., :3], axis=-1).max())
            metrics = []
            for world in range(2):
                for agent in range(3):
                    cell = {"world": world, "agent": agent}
                    for phase in ("positive", "reverse"):
                        ids = [i for i, r in enumerate(subset) if r["phase"] == phase]
                        rates = yaw_rate[ids, world, agent]
                        target = cmd[ids[0], world, agent, 3]
                        times = np.asarray([subset[i]["phase_time_s"] for i in ids])
                        aligned = rates * np.sign(target)
                        reached = np.flatnonzero(aligned >= .9 * abs(target))
                        cell[phase + "_t90_s"] = float(times[reached[0]]) if len(reached) else None
                        cell[phase + "_overshoot_fraction"] = float(max(0., aligned.max()/abs(target) - 1))
                        cell[phase + "_steady_rate_rps"] = float(rates[-10:].mean())
                    ids = [i for i, r in enumerate(subset) if r["phase"] == "stop"]
                    rates = np.abs(yaw_rate[ids, world, agent])
                    stable = np.maximum.accumulate(rates[::-1])[::-1] <= .01
                    first = np.flatnonzero(stable)
                    cell["stop_settle_s"] = subset[ids[first[0]]]["phase_time_s"] if len(first) else None
                    cell["stop_last_second_abs_rate_rps"] = float(rates[-10:].mean())
                    metrics.append(cell)
            report["agents"] = metrics
        if group == "combined":
            final = [i for i, r in enumerate(subset) if r["phase"] == "stop"][-10:]
            report["stop_last_second_max_speed_mps"] = float(np.linalg.norm(state[final, ..., 7:10], axis=-1).max())
            report["stop_last_second_max_abs_yaw_rate_rps"] = float(np.abs(yaw_rate[final]).max())
            active = [i for i, r in enumerate(subset) if r["phase"] == "move"][-10:]
            report["steady_yaw_rate_rps"] = yaw_rate[active].mean(axis=0).tolist()
            report["steady_yaw_rate_max_error_rps"] = float(np.abs(yaw_rate[active].mean(axis=0) - cmd[active[-1], ..., 3]).max())
        if group == "linear":
            vel = state[..., 7:10]
            applied = np.asarray([r["applied_world_velocity"] for r in subset])
            report["velocity_tracking_rmse_mps"] = float(np.square(vel - applied).mean()**.5)
            report["max_applied_speed_mps"] = float(np.linalg.norm(applied, axis=-1).max())
        reports[group] = report
    cells = reports["yaw"]["agents"]
    checks = {
        "yaw_positive_t90_within_1s": all(r["positive_t90_s"] is not None and r["positive_t90_s"] <= 1.01 for r in cells),
        "yaw_reverse_t90_within_1_5s": all(r["reverse_t90_s"] is not None and r["reverse_t90_s"] <= 1.51 for r in cells),
        "yaw_overshoot_under_15_percent": all(max(r["positive_overshoot_fraction"], r["reverse_overshoot_fraction"]) <= .15 for r in cells),
        "yaw_stop_within_1_5s": all(r["stop_settle_s"] is not None and r["stop_settle_s"] <= 1.51 for r in cells),
        "yaw_drift_under_20cm": reports["yaw"]["max_position_drift_m"] < .2,
        "combined_altitude_error_under_15cm": reports["combined"]["max_altitude_error_m"] < .15,
        "combined_stop_speed_under_3cmps": reports["combined"]["stop_last_second_max_speed_mps"] < .03,
        "combined_stop_yaw_under_0_01rps": reports["combined"]["stop_last_second_max_abs_yaw_rate_rps"] < .01,
        "combined_steady_yaw_error_under_0_04rps": reports["combined"]["steady_yaw_rate_max_error_rps"] < .04,
        "no_rotor_saturation": all(r["rotor_saturation_fraction"] == 0 for r in reports.values()),
        "commands_respect_2mps": reports["linear"]["max_applied_speed_mps"] <= 2.00001,
    }
    return reports, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists():
        parser.error("output already contains a report")
    import torch
    import yaml
    from racer_rmappo.flight_model import flight_model_contract
    cfg = yaml.safe_load((ROOT / "configs/isaac_single.yaml").read_text())
    cfg["scene"].update(size_m=[150., 150., 5.], flight_bounds_min_m=[-74.5,-74.5,.5],
                        flight_bounds_max_m=[74.5,74.5,4.5], obstacles=[])
    cfg["control"].update(control_hz=10., physics_steps_per_action=12, max_yaw_acceleration_rps2=2.)
    cfg["sim"]["rendering_dt"] = .1
    cfg["drone"]["yaw_control"] = ({"version": "heading_only_v1"} if args.variant == "baseline" else
        dict(version="rate_feedforward_v1", attitude_gain=.15, angular_rate_gain=.65, heading_error_limit_deg=20.))
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.isaac_vector_swarm_probe import IsaacVectorSwarmProbe
    from racer_rmappo.isaac_single_env import quaternion_yaw_wxyz
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.su17.tensor_math import quaternion_to_euler, quat_rotate_inverse
    limits = VehicleLimits.from_config(yaml.safe_load((ROOT / "configs/exploration_v3_vehicle.yaml").read_text()))
    probe = None
    exit_code = 2
    rows = []
    physics_samples = []
    try:
        probe = IsaacVectorSwarmProbe(cfg, limits, 2, [[-15.,0.,2.5],[0.,0.,2.5],[15.,0.,2.5]],
                                     enable_depth=False, world_obstacles=[[],[]])
        dt = .1
        signs = torch.tensor([[1.],[-1.]], device=probe.device)
        rates = signs * torch.tensor([[.4,.6,1.]], device=probe.device)
        status = {"collision": False, "out_of_bounds": False, "nonfinite": False}
        # Capture every physics command without forcing a CUDA-to-CPU sync here.
        def capture(module, positional, kwargs, rotors):
            root = positional[0].reshape(2,3,13)
            euler = quaternion_to_euler(root[...,3:7])
            omega_body = quat_rotate_inverse(root[...,3:7].reshape(-1,4), root[...,10:13].reshape(-1,3)).reshape(2,3,3)
            actual_rate = (omega_body[...,1]*euler[...,0].sin() + omega_body[...,2]*euler[...,0].cos()) / euler[...,1].cos().clamp_min(.1)
            err = kwargs["target_yaw"].reshape(2,3) - euler[...,2]
            err = torch.atan2(err.sin(), err.cos())
            physics_samples.append(torch.cat((actual_rate[...,None], err[...,None], rotors.detach()), dim=-1).clone())
        hook = probe.controller.register_forward_hook(capture, with_kwargs=True)
        start = time.monotonic()
        for group in ("yaw", "combined", "linear"):
            probe.reset_indices([0,1])
            if group == "yaw":
                phases = [("hover",2.), ("positive",8.), ("reverse",8.), ("stop",8.)]
            elif group == "combined":
                phases = [("hover",2.), ("move",8.), ("stop",6.)]
            else:
                phases = [("hover",2.), ("forward",6.), ("stop_forward",6.), ("backward",6.), ("stop_backward",6.)]
            for phase, seconds in phases:
                command = torch.zeros(2,3,4,device=probe.device)
                if group == "yaw" and phase in ("positive", "reverse"):
                    command[...,3] = rates * (1 if phase == "positive" else -1)
                elif group == "combined" and phase == "move":
                    command[:,0,0] = .4
                    command[:,1,1] = .4
                    command[:,2,0] = .4
                    command[...,3] = signs * torch.tensor([[.6,-.6,.6]], device=probe.device)
                elif group == "linear" and phase in ("forward", "backward"):
                    command[...,0] = torch.tensor([[.4,1.5,2.]],device=probe.device) * (1 if phase == "forward" else -1)
                for step in range(round(seconds/dt)):
                    before = quaternion_yaw_wxyz(probe.state()[...,3:7])
                    sample_start = len(physics_samples)
                    result = probe.step_velocity(command)
                    state = result["state"]
                    yaw = quaternion_yaw_wxyz(state[...,3:7])
                    actual_rate = torch.atan2((yaw-before).sin(),(yaw-before).cos())/dt
                    err = probe.target_yaw[...,0]-yaw
                    status["collision"] |= bool(result["collision"].any())
                    status["out_of_bounds"] |= bool(result["out_of_bounds"].any())
                    status["nonfinite"] |= not bool(result["finite"].all())
                    samples = torch.stack(physics_samples[sample_start:])
                    rows.append(dict(group=group, phase=phase, phase_time_s=round((step+1)*dt,5),
                                     state=state.cpu().tolist(), command=command.cpu().tolist(),
                                     applied_world_velocity=result["applied_world_velocity"].cpu().tolist(),
                                     applied_yaw_rate=result["applied_yaw_rate"][...,0].cpu().tolist(),
                                     yaw_rate=actual_rate.cpu().tolist(),
                                     heading_error=torch.atan2(err.sin(),err.cos()).cpu().tolist(),
                                     rotor_saturated=samples[...,2:].abs().ge(1-1e-6).any(-1).cpu().tolist()))
                print(f"YAW_PROBE {args.variant} {group}/{phase} complete", flush=True)
        hook.remove()
        # Reset must clear the selected world's references/PID without advancing either world.
        world1 = probe.state()[1].clone()
        target1 = probe.target_yaw[1].clone()
        last_rate1 = probe.last_yaw_rate[1].clone()
        pid_names = ("integral","previous_velocity","filtered_acceleration","filtered_feedforward","initialized")
        before_pid = {name: getattr(probe.controller.inner.pid,name)[1].clone() for name in pid_names}
        clock_before = probe.timing.snapshot()
        probe.reset_indices([0])
        selected_clear = (not bool(probe.target_yaw[0].any()) and not bool(probe.last_yaw_rate[0].any())
                          and not bool(probe.controller.previous_setpoint[0].any())
                          and all(not bool(getattr(probe.controller.inner.pid,n)[0].any()) for n in pid_names))
        independent = (torch.equal(world1,probe.state()[1]) and torch.equal(target1,probe.target_yaw[1])
                       and torch.equal(last_rate1,probe.last_yaw_rate[1])
                       and all(torch.equal(v,getattr(probe.controller.inner.pid,n)[1]) for n,v in before_pid.items())
                       and clock_before == probe.timing.snapshot())
        metrics, checks = reduce_trace(rows)
        checks.update(no_contact_or_bounds_or_nonfinite=not any(status.values()),
                      selected_reset_clears_control_state=selected_clear, other_world_untouched_by_reset=independent)
        report = dict(completed=True, passed=all(checks.values()), variant=args.variant,
                      checks=checks, status=status, metrics=metrics, physics_hz=120, policy_hz=10,
                      worlds=2, drones_per_world=3, flight_model=flight_model_contract(cfg),
                      wall_seconds=time.monotonic()-start, physics_sample_channels=["actual_yaw_rate","heading_error","rotor_0","rotor_1","rotor_2","rotor_3"])
        import numpy as np
        np.savez_compressed(output/"physics_samples.npz", samples=torch.stack(physics_samples).cpu().numpy())
        (output / "trace.json").write_text(json.dumps(rows, allow_nan=False)+"\n")
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(json.dumps(report,indent=2), flush=True)
        exit_code = 0  # Completed A/B data remain useful even if a gate fails.
    except Exception:
        (output/"failure.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if probe is not None:
            probe.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=exit_code)


if __name__ == "__main__":
    main()
