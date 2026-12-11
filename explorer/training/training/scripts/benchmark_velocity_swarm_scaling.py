#!/usr/bin/env python3
"""Bounded full-scene Isaac physics/camera/reset benchmark; no PPO update."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "training", ROOT / "third_party/OmniDrones"):
    sys.path.insert(0, str(path))


def gpu_memory():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used, total, utilization = [int(value.strip()) for value in output.split(",")]
    return {"used_mib": used, "total_mib": total, "utilization_percent": utilization}


def layout_obstacles(config, seed):
    from racer_rmappo.planned_scene_layout import make_irregular_layout

    cfg = dict(config)
    cfg["seed"] = int(seed)
    layout = make_irregular_layout(cfg)
    obstacles = []
    for index, house in enumerate(layout["buildings"]):
        obstacles.append(
            {
                "name": f"house_{index:03d}",
                "shape": "box",
                "position_m": [house["x"], house["y"], house["eaves"] * 0.5],
                "size_m": [house["width"], house["depth"], house["eaves"]],
                "yaw_rad": float(house["yaw_deg"]) * 3.141592653589793 / 180.0,
            }
        )
    for index, tree in enumerate(layout["trees"]):
        obstacles.append(
            {
                "name": f"tree_{index:03d}",
                "shape": "cylinder",
                "position_m": [tree["x"], tree["y"], tree["height"] * 0.5],
                "size_m": [2.0 * tree["radius"], 2.0 * tree["radius"], tree["height"]],
            }
        )
    for index, wall in enumerate(layout["walls"]):
        obstacles.append(
            {
                "name": f"wall_{index:03d}",
                "shape": "box",
                "position_m": [wall["x"], wall["y"], wall["height"] * 0.5],
                "size_m": [wall["width"], wall["depth"], wall["height"]],
                "yaw_rad": float(wall["yaw_deg"]) * 3.141592653589793 / 180.0,
            }
        )
    return obstacles, layout["geometry_checks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exploration_velocity_full.yaml")
    parser.add_argument("--num-worlds", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--depth-backend", choices=("rtx", "raycast"), default="rtx")
    parser.add_argument("--with-mapping", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("output already exists")
    if args.num_worlds < 1:
        parser.error("--num-worlds must be positive")
    if args.with_mapping and (args.no_depth or args.depth_backend != "raycast"):
        parser.error("--with-mapping requires --depth-backend raycast")

    import yaml

    isaac_cfg = yaml.safe_load((ROOT / "configs/isaac_single.yaml").read_text())
    from racer_rmappo.velocity_exploration_contract import (
        load_velocity_exploration_config,
        resize_pinhole_intrinsics,
    )
    experiment_cfg = load_velocity_exploration_config(args.config)
    from racer_rmappo.mid360_contract import uses_mid360
    if uses_mid360(experiment_cfg):
        parser.error('this legacy camera microbenchmark does not support rolling MID360; '
                     'use check_velocity_evaluation_startup.py for the native lidar startup gate '
                     'and train_velocity_exploration.py --max-updates 1 for training throughput')
    agents = int(experiment_cfg["scenario"]["agents_per_world"])
    layout_cfg = yaml.safe_load((ROOT / "configs/planned_site_preview.yaml").read_text())
    vehicle_cfg = yaml.safe_load((ROOT / "configs/exploration_v3_vehicle.yaml").read_text())
    isaac_cfg["scene"].update(
        size_m=[150.0, 150.0, 5.0],
        flight_bounds_min_m=[-74.5, -74.5, 0.5],
        flight_bounds_max_m=[74.5, 74.5, 4.5],
        spawn_position_m=[0.0, 0.0, 1.5],
        obstacles=[],
    )
    isaac_cfg["control"].update(
        control_hz=10.0,
        physics_steps_per_action=12,
        max_yaw_acceleration_rps2=2.0,
    )
    isaac_cfg["sim"]["rendering_dt"] = 0.1
    isaac_cfg["camera"].update(min_depth_m=0.2, max_depth_m=10.0)
    render_width, render_height = experiment_cfg["camera"]["simulation_render_resolution"]
    isaac_cfg["camera"] = resize_pinhole_intrinsics(
        isaac_cfg["camera"], int(render_width), int(render_height)
    )
    layouts, layout_checks = [], []
    for world in range(args.num_worlds):
        obstacles, checks = layout_obstacles(layout_cfg, int(layout_cfg["seed"]) + world * 1009)
        layouts.append(obstacles)
        layout_checks.append(checks)

    report = {
        "schema": "velocity_swarm_scaling_v1",
        "passed": False,
        "num_worlds": args.num_worlds,
        "agents_per_world": agents,
        "total_drones": args.num_worlds * agents,
        "depth_enabled": not args.no_depth,
        "depth_backend": None if args.no_depth else args.depth_backend,
        "mapping_enabled": args.with_mapping,
        "depth_render_resolution": [render_width, render_height],
        "ppo_updates": 0,
        "full_scene": True,
        "curriculum": False,
        "checks": {},
        "layout_checks": layout_checks,
        "experiment_config": experiment_cfg,
        "gpu_before": gpu_memory(),
    }
    from omni.isaac.kit import SimulationApp

    app = SimulationApp(dict(headless=True, multi_gpu=False, anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely

    probe = None
    exit_code = 2
    try:
        import numpy as np
        import torch
        from racer_rmappo.independent_worlds import IndependentWorldEpisodes, PerWorldSensorHistory
        from racer_rmappo.isaac_vector_swarm_probe import IsaacVectorSwarmProbe, central_spawn_grid
        from racer_rmappo.native_trajectory import VehicleLimits
        from racer_rmappo.isaac_single_env import quaternion_yaw_wxyz

        limits = VehicleLimits.from_config(vehicle_cfg)
        spawn = central_spawn_grid(agents, spacing_m=2.0, altitude_m=1.5)
        probe = IsaacVectorSwarmProbe(
            isaac_cfg,
            limits,
            args.num_worlds,
            spawn,
            spacing_m=180.0,
            world_obstacles=layouts,
            enable_depth=not args.no_depth,
            depth_backend=args.depth_backend,
        )
        report["gpu_initialized"] = gpu_memory()
        report["articulation_shape"] = list(probe.drone.shape)
        from racer_rmappo.flight_model import flight_model_contract
        report["flight_model"] = flight_model_contract(isaac_cfg)
        if hasattr(probe.drone, "dynamics_readback"):
            report["dynamics_readback"] = probe.drone.dynamics_readback()
            expected_inertia = torch.diag(torch.tensor([.0500, .0594, .0824], device=probe.device)).flatten()
            report["checks"]["su17_physical_parameters"] = bool(
                torch.allclose(probe.drone.base_link.get_masses(), torch.full_like(probe.drone.masses, 2.3397))
                and torch.allclose(probe.drone.base_link.get_inertias(), expected_inertia.expand_as(probe.drone.base_link.get_inertias()))
                and torch.allclose(probe.drone.tau_up, torch.full_like(probe.drone.tau_up, .08))
                and torch.allclose(probe.drone.tau_down, torch.full_like(probe.drone.tau_down, .12)))
        zero = torch.zeros(args.num_worlds, agents, 4, device=probe.device)
        for _ in range(5):
            step = probe.step_velocity(zero)
        if probe.depth is not None:
            capture_started = time.perf_counter()
            first = probe.capture_depth(isaac_cfg["camera"]["warmup_render_frames"])
            report["first_capture_wall_s"] = time.perf_counter() - capture_started
            if args.depth_backend == "rtx":
                report["first_capture_sources"] = len(first["sources"])
            else:
                shape = list(first["distance_to_image_plane"].shape)
                report["first_capture_shape"] = shape
                report["first_capture_sources"] = shape[0] * shape[1]
                report["raycast_mesh_vertices"] = probe.depth.mesh_vertex_count
                report["raycast_mesh_triangles"] = probe.depth.mesh_triangle_count
        history = PerWorldSensorHistory(args.num_worlds, agents, 4, 40, 64, device=probe.device)
        episodes = IndependentWorldEpisodes(
            args.num_worlds, agents, experiment_cfg["timing"]["episode_steps"], device=probe.device
        )
        mapper = scheduler = None
        if args.with_mapping:
            from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, ResponsibilityScheduler

            map_cfg = experiment_cfg["mapping"]
            mapper = GpuObservedSwarmMap(
                args.num_worlds,
                agents,
                isaac_cfg["camera"],
                size_m=experiment_cfg["scenario"]["size_m"],
                resolution_m=map_cfg["resolution_m"],
                pixel_stride=map_cfg["depth_pixel_stride"],
                free_evidence=map_cfg["evidence_free"],
                occupied_evidence=map_cfg["evidence_occupied"],
                evidence_limit=map_cfg["evidence_limit"],
                responsibility_layout=map_cfg.get("responsibility_layout", "grid"),
                responsibility_grid=map_cfg.get("responsibility_grid", (4, 4)),
                responsibility_regions=map_cfg.get("responsibility_regions", agents),
                responsibility_reference_radius_m=map_cfg.get(
                    "responsibility_reference_radius_m"
                ),
                responsibility_coverage_mode=map_cfg.get(
                    "responsibility_coverage_mode", "voxel_volume"
                ),
                device=probe.device,
            )
            scheduler = ResponsibilityScheduler(
                args.num_worlds,
                agents=agents,
                completion_threshold=map_cfg["region_completion_fraction"],
                region_centers_xy=mapper.region_centers_xy,
                device=probe.device,
            )

        capture_times = []
        fusion_times, morphology_times, crop_times = [], [], []
        peak = report["gpu_initialized"]["used_mib"]
        started = time.perf_counter()
        control_steps = args.seconds * 10
        for control in range(control_steps):
            step = probe.step_velocity(zero)
            episodes.advance(step["collision"].any(dim=1) | step["out_of_bounds"].any(dim=1))
            if mapper is not None:
                local_state = step["state"]
                crop_started = time.perf_counter()
                mapper.local_features(
                    local_state[..., :3],
                    quaternion_yaw_wxyz(local_state[..., 3:7]),
                    scheduler.active_region,
                    shape_zyx=experiment_cfg["observation"]["local_map_shape_zyx"],
                )
                torch.cuda.synchronize()
                crop_times.append(time.perf_counter() - crop_started)
            if probe.depth is not None and (control + 1) % 2 == 0:
                capture_started = time.perf_counter()
                raw = probe.capture_depth(1)
                capture_times.append(time.perf_counter() - capture_started)
                if args.depth_backend == "raycast":
                    import torch.nn.functional as functional

                    plane = raw["distance_to_image_plane"].reshape(
                        args.num_worlds * agents, 1, int(render_height), int(render_width)
                    )
                    finite = torch.isfinite(plane)
                    resize_input = torch.where(finite, plane, torch.full_like(plane, 10.0))
                    newest = functional.interpolate(
                        resize_input, size=(40, 64), mode="nearest"
                    ).reshape(args.num_worlds, agents, 1, 40, 64)
                else:
                    newest = torch.zeros(args.num_worlds, agents, 1, 40, 64, device=probe.device)
                # Map fusion is benchmarked separately; this includes actual
                # GPU camera rays and actor depth resizing for the fast backend.
                history.append(newest)
                if mapper is not None:
                    local_state = probe.state(local=True)
                    fusion_started = time.perf_counter()
                    fusion = mapper.fuse(
                        raw["distance_to_image_plane"],
                        local_state[..., :3],
                        local_state[..., 3:7],
                        active_region_ids=scheduler.active_region,
                    )
                    torch.cuda.synchronize()
                    fusion_times.append(time.perf_counter() - fusion_started)
                    morphology_started = time.perf_counter()
                    frontier = mapper.frontier_mask()
                    safe = mapper.safe_mask(map_cfg["safety_clearance_m"])
                    coverage = mapper.region_coverage()
                    if (control + 1) % 10 == 0:
                        scheduler.update(coverage, local_state[..., :3])
                    torch.cuda.synchronize()
                    morphology_times.append(time.perf_counter() - morphology_started)
                    if not torch.isfinite(fusion["assigned_new_voxels"]).all():
                        raise RuntimeError("non-finite GPU map fusion statistics")
                sources = (
                    len(raw["sources"])
                    if args.depth_backend == "rtx"
                    else int(raw["distance_to_image_plane"].shape[0] * raw["distance_to_image_plane"].shape[1])
                )
                if sources != args.num_worlds * agents:
                    raise RuntimeError("not every drone camera produced a source")
            peak = max(peak, gpu_memory()["used_mib"])
        wall = time.perf_counter() - started

        before_state = probe.state(local=True).clone()
        before_steps = episodes.steps.clone()
        before_clock = probe.timing.snapshot()
        before_history = history.depth.clone()
        before_map = mapper.state.clone() if mapper is not None else None
        before_assignment = scheduler.active_region.clone() if scheduler is not None else None
        pid = probe.controller.inner.pid if probe.controller.velocity_control else None
        pid_before = ({name: getattr(pid, name).clone() for name in (
            "integral", "previous_velocity", "filtered_acceleration", "filtered_feedforward", "initialized")}
            if pid is not None else {})
        if pid is not None:
            report["checks"]["all_agents_pid_active"] = bool(pid.initialized.all() and pid.integral.abs().sum(-1).gt(0).all())
        if mapper is not None:
            report["observed_voxels_per_world"] = (mapper.state != -1).flatten(1).sum(1).cpu().tolist()
            report["checks"]["every_world_maps_depth"] = all(n > 0 for n in report["observed_voxels_per_world"])
        probe.reset_indices([0])
        if pid is not None:
            report["checks"]["selected_pid_cleared"] = all(not bool(getattr(pid, name)[0].any()) for name in pid_before)
            report["checks"]["peer_pid_preserved"] = all(torch.equal(getattr(pid, name)[1:], before[1:]) for name, before in pid_before.items())
        history.reset_indices([0])
        if mapper is not None:
            mapper.reset_indices([0])
            scheduler.reset_indices([0])
        starts = episodes.reset_indices([0])
        after_state = probe.state(local=True).clone()
        report["checks"].update(
            articulation_shape=list(probe.drone.shape) == [args.num_worlds, agents],
            every_layout_valid=all(row["passed"] for row in layout_checks),
            finite_physics=bool(step["finite"].all()),
            no_collision=not bool(step["collision"].any()),
            no_out_of_bounds=not bool(step["out_of_bounds"].any()),
            reset_does_not_step_physics=probe.timing.snapshot() == before_clock,
            selected_world_reset=bool(
                torch.allclose(after_state[0, :, :3], torch.as_tensor(spawn, device=probe.device))
            ),
            recurrent_start_only_selected=bool(starts[0].all() and not starts[1:].any()),
            selected_history_cleared=not bool(history.depth[0].any()),
            peer_histories_preserved=bool(
                args.num_worlds == 1 or torch.equal(history.depth[1:], before_history[1:])
            ),
            peer_episode_clocks_preserved=bool(
                args.num_worlds == 1 or torch.equal(episodes.steps[1:], before_steps[1:])
            ),
            peer_vehicle_state_preserved=bool(
                args.num_worlds == 1 or torch.equal(after_state[1:], before_state[1:])
            ),
            all_camera_sources=(probe.depth is None) or report.get("first_capture_sources") == args.num_worlds * agents,
        )
        if mapper is not None:
            report["checks"].update(
                selected_map_cleared=bool((mapper.state[0] == -1).all()),
                peer_maps_preserved=bool(
                    args.num_worlds == 1 or torch.equal(mapper.state[1:], before_map[1:])
                ),
                selected_assignment_reset=bool(
                    torch.equal(scheduler.active_region[0], scheduler.home_region[0])
                ),
                peer_assignments_preserved=bool(
                    args.num_worlds == 1
                    or torch.equal(scheduler.active_region[1:], before_assignment[1:])
                ),
                frontier_and_safe_shapes=bool(
                    tuple(frontier.shape) == tuple(mapper.state.shape)
                    and tuple(safe.shape) == tuple(mapper.state.shape)
                ),
            )
        report["metrics"] = {
            "wall_s": wall,
            "sim_seconds_per_world": args.seconds,
            "aggregate_world_sim_seconds_per_wall_second": args.num_worlds * args.seconds / wall,
            "aggregate_agent_steps_per_wall_second": args.num_worlds * agents * control_steps / wall,
            "depth_capture_median_s": float(np.median(capture_times)) if capture_times else 0.0,
            "map_fusion_median_s": float(np.median(fusion_times)) if fusion_times else 0.0,
            "map_morphology_median_s": float(np.median(morphology_times)) if morphology_times else 0.0,
            "local_crop_median_s": float(np.median(crop_times)) if crop_times else 0.0,
            "gpu_peak_used_mib": peak,
            "gpu_peak_fraction": peak / report["gpu_before"]["total_mib"],
        }
        report["physics_timing"] = probe.timing.report()
        report["passed"] = all(report["checks"].values())
        exit_code = 0 if report["passed"] else 2
    except BaseException:
        report["exception"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        report["gpu_final"] = gpu_memory()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if probe is not None:
            probe.close()
        print(
            "VELOCITY_SWARM_SCALING_RESULT="
            + json.dumps(
                {
                    "passed": report["passed"],
                    "num_worlds": report["num_worlds"],
                    "total_drones": report["total_drones"],
                    "checks": report["checks"],
                    "metrics": report.get("metrics"),
                }
            ),
            flush=True,
        )
        close_simulation_app_safely(
            app, hard_exit_after_shutdown=True, process_exit_code=exit_code
        )


if __name__ == "__main__":
    main()

