#!/usr/bin/env python3
"""S1 real-depth/observation execution check; not PPO or RACER optimizer acceptance."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "training", ROOT / "third_party" / "OmniDrones"):
    sys.path.insert(0, str(source))


def run(args, cfg, task):
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=args.headless, multi_gpu=False,
                             anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe = None
    code = 1
    report = dict(schema="exploration_v3_s1", passed=False,
                  scope="real_depth_and_diagnostic_viewpoint_execution",
                  planner_backend="diagnostic_route_follower",
                  racer_optimizer_connected=False, ppo_connected=False,
                  config=cfg, exploration_config=task, case=args.case, frames=[], trace=[], checks={})
    try:
        import numpy as np
        from racer_rmappo.isaac_single_env import IsaacSingleDroneProbe, validate_probe_config
        from racer_rmappo.exploration_mapping import (
            MapSpec, ObservedVoxelMap, FrameStamp, FREE, OCCUPIED, UNKNOWN, ray_cells,
        )
        from racer_rmappo.exploration_planning import (
            generate_candidates, astar, clearance_mask, DiagnosticRouteFollower, GoalRequest,
        )
        if task["execution"]["backend"] != "diagnostic_route_follower":
            raise ValueError("this probe cannot claim to run the RACER backend")
        cfg["control"]["reference_boundary_margin_m"] = task["execution"]["reference_boundary_margin_m"]
        validate_probe_config(cfg)
        probe = IsaacSingleDroneProbe(cfg, render=not args.headless)
        probe.render_on_step = False
        probe.consume_initial_reset_telemetry()
        initial = probe.synchronize_pose_to_renderer(1)
        mc, pc, sc = task["map"], task["planning"], task["sensor"]
        spec = MapSpec(tuple(mc["origin"]),tuple(mc["shape"]),mc["resolution"],mc["frame_id"])
        mapper = ObservedVoxelMap(spec,"isaac_s1_0")
        mapper.add_surveyed_launch_box(mc["surveyed_launch_min_m"],mc["surveyed_launch_max_m"])
        sequence = 0
        def capture_fuse(warmup, name=None):
            nonlocal sequence
            before = probe.timing.snapshot()
            frames = probe.depth_camera.capture(warmup_frames=warmup)
            telemetry = probe.telemetry()
            if probe.timing.snapshot()[0] != before[0]:
                raise RuntimeError("camera capture advanced physics")
            depth = frames[sc["kind"]].cpu().numpy()
            stamp = FrameStamp(mapper.episode_id,"drone_0",sequence,probe.timing.physics_time_s)
            fusion = mapper.fuse(depth,telemetry["position_m"],telemetry["orientation_wxyz"],
                                 cfg["camera"],stamp,kind=sc["kind"],stride=sc["pixel_stride"])
            report["frames"].append(dict(stamp=asdict(stamp),fusion=asdict(fusion),
                                         position_m=telemetry["position_m"],
                                         orientation_wxyz=telemetry["orientation_wxyz"]))
            if name:
                snap=mapper.snapshot()
                np.savez_compressed(args.output/name,depth=depth,state=snap.state,
                                    sensor_seen=snap.sensor_seen,trusted_launch=snap.trusted_launch,
                                    position=np.array(telemetry["position_m"]),
                                    orientation_wxyz=np.array(telemetry["orientation_wxyz"]),
                                    origin=np.array(spec.origin),resolution=spec.resolution)
            sequence += 1
            return fusion, depth, stamp, telemetry
        first, depth, first_stamp, telemetry = capture_fuse(cfg["camera"]["warmup_render_frames"],"initial_map.npz")
        replay=mapper.fuse(depth,telemetry["position_m"],telemetry["orientation_wxyz"],
                           cfg["camera"],first_stamp,kind=sc["kind"],stride=sc["pixel_stride"])
        snap=mapper.snapshot()
        # Independent fixture assertions; these coordinates never enter mapper/candidates.
        canonical_wall=next((o for o in cfg["scene"]["obstacles"] if o["name"]=="contact_wall"),None)
        fixture_matches=(canonical_wall is not None and canonical_wall["position_m"]==[4.,0.,1.5]
                         and canonical_wall["size_m"]==[1.,3.,3.])
        report["checks"].update(
            fixture_matches=fixture_matches,
            initial_frame_valid=first.accepted and first.valid_rays>0,
            duplicate_has_no_effect=not replay.accepted and replay.revision==first.revision,
            launch_is_separate=bool(snap.trusted_launch.any()) and first.new_sensor_voxels>0,
            observed_free_in_front=int(snap.state[spec.index([2.25,.1,1.75])])==FREE,
            wall_surface_occupied=any(int(snap.state[spec.index([x,.1,1.75])])==OCCUPIED for x in [3.25,3.75]),
            behind_wall_unknown=int(snap.state[spec.index([4.75,.1,1.75])])==UNKNOWN,
        )
        margin=cfg["control"]["reference_boundary_margin_m"]
        bounds=(np.array(cfg["scene"]["flight_bounds_min_m"])+margin,
                np.array(cfg["scene"]["flight_bounds_max_m"])-margin)
        batch=generate_candidates(snap,telemetry["position_m"],slots=pc["slots"],
                                  clearance_m=pc["clearance_m"],bounds=bounds,
                                  local_route_m=pc["local_route_m"],standoff_m=pc["frontier_standoff_m"],camera=cfg["camera"])
        report["candidate_batch"]=asdict(batch)
        report["action_mask"]=batch.action_mask
        # Deterministic plumbing baseline, replaced by PPO in S4; no territories.
        feasible=[]
        for i, pose in enumerate(batch.slots):
            if pose is None or math.dist(pose.position_m,telemetry["position_m"])<.5:
                continue
            route=astar(snap,telemetry["position_m"],pose.position_m,pc["clearance_m"],bounds)
            if route.status=="OK" and route.length_m<=2.5:
                turn=abs(math.atan2(math.sin(pose.yaw_rad-telemetry["yaw_rad"]),math.cos(pose.yaw_rad-telemetry["yaw_rad"])))
                if args.case == "large_turn" and not .7 <= turn <= 1.7:
                    continue
                feasible.append((turn+.3*route.length_m,pose.candidate_id,i,route))
        if not feasible:
            raise RuntimeError("no short reachable observation pose; WAIT, not exploration success")
        _,_,index,route=min(feasible)
        pose=batch.resolve(index,batch.batch_id)
        request=GoalRequest(mapper.episode_id,"drone_0","s1_goal_0",batch.batch_id,
                            snap.revision,pose,probe.timing.physics_time_s)
        report.update(goal_request=asdict(request),route=asdict(route),selected_action=index,
                      selection_backend="diagnostic_short_route_small_turn")
        follower=DiagnosticRouteFollower(route,pose,task["execution"]["cruise_mps"])
        sensor_steps=round(cfg["control"]["control_hz"]/sc["fusion_hz"])
        decision_steps=round(cfg["control"]["control_hz"]/pc["decision_hz"])
        if sensor_steps<1 or decision_steps<1:
            raise ValueError("invalid frequency ratios")
        for hz,steps in [(sc["fusion_hz"],sensor_steps),(pc["decision_hz"],decision_steps)]:
            if not math.isclose(hz*steps,cfg["control"]["control_hz"]):
                raise ValueError("probe requires integer control/fusion/decision rate ratios")
        print(f"EXPLORATION_START candidate={pose.candidate_id} target={pose.position_m} yaw={pose.yaw_rad:.3f} route={route.length_m:.3f}m",flush=True)
        observed=False
        safe=True
        for step in range(1,round(task["execution"]["max_duration_s"]*cfg["control"]["control_hz"])+1):
            if step%decision_steps==1:
                current=mapper.snapshot()
                safe_cells=clearance_mask(current,pc["clearance_m"],bounds)
                remaining=[tuple(telemetry["position_m"]),*follower.route.points[follower.index:]]
                still_safe=all(safe_cells[cell] for a,b in zip(remaining,remaining[1:])
                               for cell in ray_cells(spec,a,b))
                if not still_safe:
                    raise RuntimeError("route invalidated: diagnostic abort; RACER BRAKING/WAIT pending")
            command=follower.command(telemetry["position_m"],telemetry["yaw_rad"])
            telemetry,_=probe.step(command)
            safe &= telemetry["finite"] and not telemetry["collision"] and not telemetry["out_of_bounds"]
            reached=follower.pose_reached(telemetry["position_m"],telemetry["yaw_rad"],
                                         telemetry["speed_mps"],telemetry["up_z"])
            row=dict(step=step,time_s=probe.timing.physics_time_s,position_m=telemetry["position_m"],
                     yaw_rad=telemetry["yaw_rad"],speed_mps=telemetry["speed_mps"],
                     up_z=telemetry["up_z"],command_body=list(command),
                     collision=telemetry["collision"],out_of_bounds=telemetry["out_of_bounds"],
                     timing=telemetry["timing_step"],pose_reached=reached,
                     map_revision=mapper.revision,high_level_action="CONTINUE")
            if step%sensor_steps==0:
                fused,_,_,_=capture_fuse(1,"final_map.npz" if reached else None)
                row["fusion"]=asdict(fused)
                observed=reached and fused.accepted and fused.valid_rays>0 and fused.free_updates+fused.occupied_updates>0
            row["observation_completed"]=observed
            report["trace"].append(row)
            if step%40==0 or observed:
                print(f"[exploration] step={step} distance={math.dist(telemetry['position_m'],pose.position_m):.3f} map={mapper.revision} observed={observed}",flush=True)
            if observed or not safe:
                break
        timing=probe.timing.report()
        report["checks"].update(
            actual_translation=math.dist(initial["position_m"],telemetry["position_m"])>.3,
            pose_and_new_frame=observed,
            additional_novel_voxels=sum(f["fusion"]["new_sensor_voxels"] for f in report["frames"][1:])>0,
            no_collision_or_oob=safe,
            physics_timing_valid=timing["valid"],
        )
        report["physics_timing"]=timing
        report["final_telemetry"]=telemetry
        report["new_sensor_voxels"]=sum(f["fusion"]["new_sensor_voxels"] for f in report["frames"])
        report["passed"]=all(report["checks"].values())
        code=0 if report["passed"] else 2
    except BaseException:
        report["exception"]=traceback.format_exc()
        traceback.print_exc()
    finally:
        sources=[Path(__file__),ROOT/"training/racer_rmappo/exploration_mapping.py",
                 ROOT/"training/racer_rmappo/exploration_planning.py",args.config,args.task_config]
        report["source_sha256"]={str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print("EXPLORATION_RESULT="+("PASS" if report["passed"] else "FAIL"),flush=True)
        print(f"EXPLORATION_REPORT={args.output/'report.json'}",flush=True)
        try:
            if probe:
                probe.close()
        except BaseException:
            code=1
            traceback.print_exc()
        probe=None
        gc.collect()
        close_simulation_app_safely(app,hard_exit_after_shutdown=bool(cfg["app"].get("hard_exit_after_shutdown",False)),process_exit_code=code)
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/isaac_single.yaml")
    parser.add_argument("--task-config",type=Path,default=ROOT/"configs/exploration_v3_single.yaml")
    parser.add_argument("--headless",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--case", choices=("small_turn", "large_turn"), default="small_turn")
    parser.add_argument("--output",type=Path,required=True,help="new directory (will not overwrite previous evidence)")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import yaml
    return run(args,yaml.safe_load(args.config.read_text()),yaml.safe_load(args.task_config.read_text()))


if __name__=="__main__":
    raise SystemExit(main())
