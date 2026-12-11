#!/usr/bin/env python3
"""Deterministic full-scene evaluation for velocity_exploration_v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "training", ROOT / "third_party/OmniDrones"):
    sys.path.insert(0, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exploration_student_mid360_sixteen_agent_50hz.yaml")
    parser.add_argument("--isaac-config", type=Path, default=ROOT / "configs/isaac_single.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--num-worlds", type=int, default=8)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument('--single-mission', action='store_true',
                        help='one world, first collision/bounds/success/timeout ends evaluation; no joined reset episodes')
    parser.add_argument('--continue-survivors', action='store_true',
                        help='retire each failed drone; surviving drones continue the same mission')
    parser.add_argument('--allow-volume-transfer', action='store_true',
                        help='explicitly evaluate a legacy actor with the new observed-volume features')
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout-seed", type=int, default=None,
                        help="override the static scene-layout seed for a held-out map set")
    parser.add_argument("--episode-seconds", type=float, default=None,
                        help="override only the world timeout; preserve and cap the trained policy clock")
    parser.add_argument("--legacy-hummingbird", action="store_true",
                        help="explicitly reproduce legacy Hummingbird/Lee checkpoints in an isolated evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--cold-runtime-cache',action='store_true',
                        help='ignore the verified warm cache seed after a native startup failure')
    args = parser.parse_args()
    if (args.steps < 1 or args.num_worlds < 1 or args.output.exists()
            or args.output.with_suffix(".maps.npz").exists()):
        parser.error("positive steps/worlds and a new output path required")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint missing: {args.checkpoint}")
    if args.single_mission and (args.num_worlds != 1 or args.stochastic):
        parser.error('--single-mission requires --num-worlds 1 and deterministic actions')
    if args.continue_survivors and not args.single_mission:
        parser.error('--continue-survivors requires --single-mission')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import torch, yaml
    from racer_rmappo.velocity_exploration_contract import (
        load_velocity_exploration_config, resize_pinhole_intrinsics, policy_clock_steps,
        require_policy_clock_compatibility,
    )
    from racer_rmappo.velocity_coverage_diagnostics import (
        VelocityCoverageDiagnostics, evaluation_episode_steps, validate_evaluation_flight_model,
    )
    from racer_rmappo.flight_model import flight_model_contract
    from racer_rmappo.velocity_reference import require_reference_compatibility
    from racer_rmappo.explorable_volume import volume_feature_transfer
    experiment = load_velocity_exploration_config(args.config)
    agents = int(experiment["scenario"]["agents_per_world"])
    isaac = yaml.safe_load(args.isaac_config.read_text())
    from racer_rmappo.velocity_timing import configure_native_timing
    configure_native_timing(isaac, experiment['timing'])
    if args.legacy_hummingbird:
        isaac["drone"]["model"] = "Hummingbird"
        isaac["drone"]["controller"] = {"version": "lee_position_v1"}
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != "velocity_exploration_v1":
        parser.error("wrong checkpoint schema")
    try:
        transferred = volume_feature_transfer(checkpoint['config'], experiment, allow_transfer=args.allow_volume_transfer)
        require_reference_compatibility(checkpoint.get("config", {}), experiment, allow_transfer=transferred)
        require_policy_clock_compatibility(checkpoint['config'], experiment)
        runtime_contract = flight_model_contract(isaac)
        flight_validation = validate_evaluation_flight_model(
            checkpoint, runtime_contract, legacy_hummingbird=args.legacy_hummingbird
        )
        episode_steps = evaluation_episode_steps(
            experiment["timing"]["policy_hz"], experiment["timing"]["episode_steps"], args.episode_seconds
        )
    except ValueError as exc:
        parser.error(str(exc))
    layout = yaml.safe_load((ROOT / "configs/planned_site_preview.yaml").read_text())
    if args.layout_seed is not None:
        layout["seed"] = int(args.layout_seed)
    vehicle = yaml.safe_load((ROOT / "configs/exploration_v3_vehicle.yaml").read_text())
    isaac["scene"].update(size_m=[150.,150.,5.], flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5], spawn_position_m=[0.,0.,1.5], obstacles=[])
    isaac["control"]["max_yaw_acceleration_rps2"] = 2.
    from racer_rmappo.mid360_contract import configure_native_perception, configure_vehicle_geometry, uses_mid360
    configure_native_perception(isaac, experiment)
    configure_vehicle_geometry(vehicle, experiment)

    report={"schema":"velocity_exploration_v1_evaluation","passed":False,"checkpoint":str(args.checkpoint.resolve()),
        "steps":args.steps,"worlds":args.num_worlds,"agents_per_world":agents,
        "single_mission":args.single_mission,
        "collision_protocol":'individual_retirement_v1' if args.continue_survivors else 'whole_swarm_terminal_v1',
        "target_coverage":float(experiment['mapping'].get('team_completion_coverage', .9)),
        'coverage_metric':experiment['mapping'].get('evaluation_coverage_metric', 'horizontal_columns_v1'),
        'allow_volume_transfer':args.allow_volume_transfer,
        "deterministic":not args.stochastic,"seed":args.seed,
        "layout_seed":int(layout["seed"]),
        "metrics_protocol_version":3 if experiment.get('completion',{}).get('mode')=='bounded_cleanup' else 2,
        "flight_model_contract":runtime_contract,"flight_model_validation":flight_validation,
        "episode_steps":episode_steps,"episode_seconds":episode_steps / experiment["timing"]["policy_hz"],
        "policy_clock_training_steps":policy_clock_steps(experiment['timing']),"policy_clock_capped_at_one":True,
        "depth_backend":"mid360" if uses_mid360(experiment) else "raycast",
        "depth_source":("Rolling MID360 radial returns with per-point poses and self/peer occlusion"
                        if uses_mid360(experiment) else "Warp static scene mesh; Isaac physics"),
        "perception_contract":experiment.get('perception'),
        "metric_definitions":{
            "home_coverage":"Time mean of unweighted world/home-region coverage, not final coverage.",
            "maximum_home_coverage_mean":"Mean of each world/home-region historical maximum, possibly across resets.",
            "minimum_rvo_peer_clearance_m":"Global minimum across all steps/worlds/agents (protocol v2).",
            "time_mean_minimum_rvo_peer_clearance_m":"Time mean of per-step minima; the old v1 minimum field used this value.",
            "time_to_target_s":"First safe target crossing in a successful mission, before bounded cleanup ends.",
            "duration_s":"Full mission duration including bounded cleanup, capped by episode deadline.",
        }}
    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    app=create_isolated_simulation_app(args.output.parent/'isaac_runtime'/args.output.stem,role='evaluation',
                                      use_cache_seed=not args.cold_runtime_cache)
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import make_velocity_backend
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    from racer_rmappo.velocity_agent_metrics import PerAgentVelocityMetrics
    backend=None;exit_code=2
    try:
        torch.manual_seed(args.seed)
        backend=make_velocity_backend(experiment,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=args.num_worlds,training=False)
        if args.continue_survivors:
            from racer_rmappo.survivor_evaluation import enable_survivor_evaluation
            enable_survivor_evaluation(backend)
            report['failure_model'] = dict(body='removed to isolated parking pose; no wreck obstacle',
                sensing='disabled after failure; pre-failure shared map retained',
                communication='failed teammate tokens masked',
                scheduler='orphan region ownership transferred to nearest survivor; finish current owned region first',
                policy='supplied checkpoint weights; no online training; no expert viewpoint',
                coverage_denominator='unchanged full explorable free volume')
        backend.episodes.episode_steps = episode_steps
        diagnostics = VelocityCoverageDiagnostics(
            args.num_worlds, agents, experiment["timing"]["policy_hz"],
            snapshot_steps=[policy_clock_steps(experiment['timing']), args.steps],
            volume_reference=backend.volume_reference,
            save_observed_state=experiment.get('evaluation', {}).get('save_observed_state', False),
        )
        if backend.volume_reference is not None:
            diagnostics.snapshot_steps.add(6000)
            diagnostics.snapshot_steps.add(12000)
            report['volume_reference'] = backend.volume_reference.report()
        backend.diagnostic_observer = diagnostics
        actor=make_velocity_actor(experiment).to(backend.device).eval()
        actor.load_state_dict(checkpoint["actor"],strict=True)
        from racer_rmappo.learned_viewpoint import is_student_policy
        if is_student_policy(experiment):
            if backend.pose_teacher is not None:
                raise RuntimeError('evaluation must not construct the pose expert')
            report.update(actor_architecture=experiment['policy']['architecture'],
                reference_source='student_policy', expert_pose_provider_active=False,
                expert_pose_queries=0, pose_decision_hz=experiment['student_viewpoint']['decision_hz'],
                cleanup_distance_metric='xy_box_distance_lower_bound')
        observation,_=backend.reset();hidden=actor.initial_hidden(args.num_worlds,agents,backend.device)
        per_agent = PerAgentVelocityMetrics(agents, backend.device)
        sums={};maximum_radius=0.;maximum_home=torch.zeros(args.num_worlds,agents,device=backend.device)
        collision_episodes=timeout_episodes=successful_episodes=0;trajectory=[];started=time.monotonic()
        per_world_collision=torch.zeros(args.num_worlds,dtype=torch.long,device=backend.device)
        per_world_out_of_bounds=torch.zeros_like(per_world_collision)
        obstacle_collision_episodes=peer_collision_episodes=unclassified_collision_episodes=0
        collision_events=[]
        geofence_blocked_sum = torch.zeros(agents, device=backend.device)
        actual_steps = 0
        milestone_times = {.9: None, .95: None, 1.0: None}
        recovery_times = {.9: None, .95: None, 1.0: None}
        ever_collision = torch.zeros(args.num_worlds, dtype=torch.bool, device=backend.device)
        ever_bounds = torch.zeros_like(ever_collision)
        coverage_at_first_failure = None
        from racer_rmappo.velocity_long_run import record_coverage_milestones
        horizontal_envelope=(
            experiment["vehicle"]["dimensions_m"][0]**2
            +experiment["vehicle"]["dimensions_m"][1]**2
        )**.5
        for step in range(args.steps):
            with torch.no_grad():
                action,_,entropy,next_hidden=actor.step(
                    observation,hidden,deterministic=not args.stochastic
                )
            observation,_,reward,done,info=backend.step(action)
            actual_steps = step + 1
            ever_collision |= info['collision'].any(-1)
            ever_bounds |= info['out_of_bounds'].any(-1)
            if args.single_mission:
                record_coverage_milestones(milestone_times, float(info['whole_map_coverage'][0]),
                    actual_steps / experiment['timing']['policy_hz'],
                    healthy=not bool(ever_collision[0] | ever_bounds[0]))
                if args.continue_survivors:
                    record_coverage_milestones(recovery_times, float(info['whole_map_coverage'][0]),
                        actual_steps / experiment['timing']['policy_hz'], healthy=bool(info['agent_alive'][0].any()))
                    if coverage_at_first_failure is None and bool(info['newly_failed'].any()):
                        coverage_at_first_failure = float(info['whole_map_coverage'][0])
            per_agent.observe(info)
            geofence_blocked = ((info['horizontal_geofence_margin_m'] < 1.) &
                (torch.linalg.vector_norm(info['command_body_velocity_mps'][..., :2], dim=-1) > .3) &
                (torch.linalg.vector_norm(info['applied_world_velocity_mps'][..., :2], dim=-1) < .1))
            geofence_blocked_sum += geofence_blocked.float().mean(0)
            done_agents=done[:,None].expand(-1,agents);hidden=next_hidden*(~done_agents).unsqueeze(-1)
            if args.continue_survivors:
                hidden *= info['agent_alive'][..., None]
            radius=torch.linalg.vector_norm(info["position_local"][...,:2],dim=-1)
            maximum_radius=max(maximum_radius,float(radius.max()));maximum_home=torch.maximum(maximum_home,info["home_coverage"])
            collision_world=info["collision"].any(-1)
            out_of_bounds_world=info["out_of_bounds"].any(-1)
            collision_episodes+=int(collision_world.sum())
            per_world_collision+=collision_world.long()
            per_world_out_of_bounds+=out_of_bounds_world.long()
            # Classification uses exact scene/peer geometry only for diagnosis;
            # these values never enter the actor observation.
            obstacle_contact=(
                info["collision"]&(info["obstacle_clearance_m"]<=.15)
            ).any(-1)&collision_world
            diagnostic_peer = (torch.where(info['newly_failed'], info['fault_nearest_peer_center_distance_m'],
                               info['nearest_peer_center_distance_m']) if args.continue_survivors
                               else info['nearest_peer_center_distance_m'])
            peer_contact=(
                info["collision"]
                &(diagnostic_peer-horizontal_envelope<=.15)
            ).any(-1)&collision_world
            obstacle_collision_episodes+=int(obstacle_contact.sum())
            peer_collision_episodes+=int(peer_contact.sum())
            unclassified_collision_episodes+=int(
                (collision_world&~(obstacle_contact|peer_contact)).sum()
            )
            for world in torch.nonzero(collision_world,as_tuple=True)[0].tolist():
                collided_agents=torch.nonzero(info["collision"][world],as_tuple=True)[0]
                collision_events.append({
                    "step":step,"world":world,"agents":collided_agents.cpu().tolist(),
                    "positions_m":info["position_local"][world,collided_agents].cpu().tolist(),
                    "velocities_mps":(info['fault_state'][world,collided_agents,7:10] if args.continue_survivors
                                      else info["velocity_local"][world,collided_agents]).cpu().tolist(),
                    "normalized_actions":action[world,collided_agents].cpu().tolist(),
                    "obstacle_clearance_m":info["obstacle_clearance_m"][world,collided_agents].cpu().tolist(),
                    "minimum_depth_m":info["minimum_depth_m"][world,collided_agents].cpu().tolist(),
                    "inflated_obstacle_fraction":info["local_inflated_obstacle_fraction"][world,collided_agents].cpu().tolist(),
                    "contact_force_n":info["max_contact_force_n"][world,collided_agents].cpu().tolist(),
                    "time_s":actual_steps/experiment['timing']['policy_hz'],
                    "survivors_after":int(info['agent_alive'][world].sum()) if args.continue_survivors else None,
                    "mission_continues":not bool(done[world]),
                })
            timeout_episodes+=int(info["truncated"].sum());successful_episodes+=int(info["team_completed"].sum())
            assigned_total=info["assigned_new_voxels"].sum()
            team_total=info["team_unique_new_voxels"].sum().clamp_min(1.)
            values={"reward":reward.mean(),"radius":radius.mean(),"home_coverage":info["home_coverage"].mean(),
                "new_voxels":info["team_unique_new_voxels"].mean(),"action_l2":torch.linalg.vector_norm(action[...,:4],dim=-1).mean(),
                "horizontal_action_l2":torch.linalg.vector_norm(action[...,:2],dim=-1).mean(),
                "abs_vertical_action":action[...,2].abs().mean(),"abs_yaw_action":action[...,3].abs().mean(),
                "mean_body_vx_action":action[...,0].mean(),
                "reverse_action_fraction":(action[...,0]<0.).float().mean(),
                "mean_body_vx_mps":info["body_velocity_local_mps"][...,0].mean(),
                "measured_reverse_fraction":(info["body_velocity_local_mps"][...,0]<-.05).float().mean(),
                "mean_forward_command_mps":info["command_body_velocity_mps"][...,0].mean(),
                "mean_abs_yaw_command_rps":info["command_yaw_rate_rps"].abs().mean(),
                "mean_abs_yaw_rate_rps":info["measured_yaw_rate_rps"].abs().mean(),
                "abs_lateral_action":action[...,1].abs().mean(),
                "assigned_new_voxels":info["assigned_new_voxels"].mean(),
                "assigned_information_fraction":assigned_total/team_total,
                "entropy":entropy.mean(),"near_peer":info["reward_components"]["near_peer"].mean(),
                "information_gain":(info["reward_components"]["information_gain"] +
                    info["reward_components"].get('late_information_gain', 0.)).mean(),
                "rule_potential":info["reward_components"]["rule_potential"].mean(),
                "action_smoothness":info["reward_components"]["action_smoothness"].mean(),
                "blind_motion":info["reward_components"]["blind_motion"].mean(),
                "near_obstacle":info["reward_components"]["near_obstacle"].mean(),
                "predictive_obstacle":info["reward_components"]["predictive_obstacle"].mean(),
                "action_conditioned_obstacle":info["reward_components"]["action_conditioned_obstacle"].mean(),
                "predictive_peer":info["reward_components"]["predictive_peer"].mean(),
                "rvo_peer":info["reward_components"]["rvo_peer"].mean(),
                "time_mean_minimum_rvo_peer_clearance_m":info["rvo_predicted_peer_clearance_m"].amin()}
            for key in ('lidar_frame_fresh', 'lidar_frame_age_s', 'lidar_valid_bin_fraction', 'lidar_has_valid_return', 'lidar_visibility_score'):
                if key in info:
                    values[key] = info[key].float().mean()
            for key,value in values.items():sums[key]=sums.get(key,0.)+float(value)
            if step%10==0 or step == args.steps - 1 or (args.single_mission and bool(done[0])) or (
                    args.continue_survivors and bool(info['newly_failed'].any())):
                trajectory.append({"step":step,"positions":info["position_local"].detach().cpu().tolist(),
                    "time_s":(step+1)/experiment["timing"]["policy_hz"],
                    "episode_ids":info["episode_ids"].detach().cpu().tolist(),
                    "episode_steps":info["episode_steps"].detach().cpu().tolist(),
                    "home_coverage":info["home_coverage"].detach().cpu().tolist(),
                    "supporting":info["supporting"].detach().cpu().tolist(),
                    "actions":action.detach().cpu().tolist(),
                    "velocity_local_mps":info["velocity_local"].detach().cpu().tolist(),
                    "body_velocity_local_mps":info["body_velocity_local_mps"].detach().cpu().tolist(),
                    "command_body_velocity_mps":info["command_body_velocity_mps"].detach().cpu().tolist(),
                    "command_yaw_rate_rps":info["command_yaw_rate_rps"].detach().cpu().tolist(),
                    "measured_yaw_rate_rps":info["measured_yaw_rate_rps"].detach().cpu().tolist(),
                    "active_region":info["active_region"].detach().cpu().tolist(),
                    "applied_world_velocity_mps":info['applied_world_velocity_mps'].detach().cpu().tolist(),
                    "horizontal_geofence_margin_m":info['horizontal_geofence_margin_m'].detach().cpu().tolist(),
                    "minimum_depth_m":info["minimum_depth_m"].detach().cpu().tolist(),
                    "obstacle_clearance_m":info["obstacle_clearance_m"].detach().cpu().tolist(),
                    "inflated_obstacle_fraction":info["local_inflated_obstacle_fraction"].detach().cpu().tolist(),
                    "predictive_obstacle_reward":info["reward_components"]["predictive_obstacle"].detach().cpu().tolist(),
                    "action_conditioned_obstacle_clearance_m":(
                        info["action_conditioned_obstacle_clearance_m"].detach().cpu().tolist()
                        if "action_conditioned_obstacle_clearance_m" in info else None
                    ),
                    "action_conditioned_obstacle_reward":info["reward_components"]["action_conditioned_obstacle"].detach().cpu().tolist()})
                for key in ('lidar_frame_fresh','lidar_frame_age_s','lidar_valid_bin_fraction',
                            'lidar_has_valid_return','lidar_minimum_valid_range_m','lidar_visibility_score',
                            'reference_position_local','reference_yaw_rad','reference_is_viewpoint',
                            'reference_expected_gain','reference_generation','reference_switched',
                            'reference_kind','reference_realized_gain','reference_global_destination',
                            'reference_failed_assignments','reference_transfer_assignments',
                            'reference_destination_age_s','reference_destination_stagnation_s',
                            'reference_destination_route_m','reference_destination_retired',
                            'reference_destination_retire_reason','reference_destination_failures',
                            'cleanup_task_active','cleanup_task_id','cleanup_task_bounds','cleanup_task_phase',
                            'cleanup_task_age_s','cleanup_task_stagnation_s','cleanup_task_remaining_route_m',
                            'cleanup_patch_count','cleanup_task_retired','cleanup_task_finish_reason',
                            'student_goal_selected','student_goal_invalid','student_goal_generation',
                            'student_goal_age_s','student_goal_check_due',
                            'agent_alive','newly_failed','failure_time_s','region_owner'):
                    if key in info:trajectory[-1][key]=info[key].detach().cpu().tolist()
            if args.single_mission and bool(done[0]):
                break
            if args.continue_survivors and (actual_steps % 1000 == 0 or bool(info['newly_failed'].any())):
                print(json.dumps(dict(event='survivor_progress',step=actual_steps,
                    time_s=actual_steps/experiment['timing']['policy_hz'],
                    coverage=float(info['whole_map_coverage'][0]),
                    surviving_agents=int(info['agent_alive'][0].sum()),
                    newly_failed=torch.nonzero(info['newly_failed'][0],as_tuple=True)[0].cpu().tolist())),flush=True)
        coverage_report = diagnostics.report(args.output.with_suffix(".maps.npz"))
        report['requested_steps'] = args.steps
        report['steps'] = actual_steps
        if args.single_mission:
            from racer_rmappo.velocity_long_run import single_mission_result
            measurement = coverage_report['final_measurement']
            report['mission'] = single_mission_result(
                coverage=measurement['whole_map_coverage'][0],
                home_coverage=measurement['region_coverage'][0],
                collision=bool(ever_collision[0]), out_of_bounds=bool(ever_bounds[0]),
                timeout=bool(info['truncated'][0]), steps=actual_steps,
                policy_hz=experiment['timing']['policy_hz'], target=report['target_coverage'],
                milestone_times=milestone_times, completed=bool(info['team_completed'][0]))
            if 'completion_finish_code' in info:
                report['mission']['completion_finish_code'] = int(info['completion_finish_code'][0])
            report['mission']['completion_policy'] = experiment.get('completion', {'mode':'immediate'})
            if args.continue_survivors:
                mission = report['mission']
                remaining = int(info['agent_alive'][0].sum())
                mission.update(surviving_agents=remaining, lost_agents=agents-remaining,
                    failure_time_s=info['failure_time_s'][0].cpu().tolist(),
                    alive_at_end=info['agent_alive'][0].cpu().tolist(),
                    coverage_at_first_failure=coverage_at_first_failure,
                    strict_collision_free_success=mission['success'],
                    recovery_success=remaining>0 and mission['final_whole_map_coverage']>=report['target_coverage'],
                    recovery_time_to_90_s=recovery_times[.9], recovery_time_to_95_s=recovery_times[.95],
                    reason=('all_agents_lost' if remaining==0 else 'completed' if bool(info['team_completed'][0])
                            else 'timeout' if bool(info['truncated'][0]) else 'evaluation_deadline'))
        report.update(passed=True,checkpoint_update=int(checkpoint.get("update_index",-1)),
            checkpoint_agent_transitions=int(checkpoint.get("agent_transitions",-1)),
            metrics={**{key:value/actual_steps for key,value in sums.items()},"maximum_radius_m":maximum_radius,
                "minimum_rvo_peer_clearance_m":coverage_report["minimum_rvo_peer_clearance_m"],
                "maximum_home_coverage_mean":float(maximum_home.mean()),"maximum_home_coverage_max":float(maximum_home.max()),
                "collision_episodes":collision_episodes,"timeout_episodes":timeout_episodes,
                "collision_episodes_per_world":per_world_collision.cpu().tolist(),
                "out_of_bounds_episodes_per_world":per_world_out_of_bounds.cpu().tolist(),
                "obstacle_collision_episodes":obstacle_collision_episodes,
                "peer_collision_episodes":peer_collision_episodes,
                "unclassified_collision_episodes":unclassified_collision_episodes,
                "successful_episodes":successful_episodes,
                "geofence_blocked_fraction":float(geofence_blocked_sum.mean()/actual_steps),
                "geofence_blocked_fraction_per_agent":(geofence_blocked_sum/actual_steps).cpu().tolist(),
                "sampled_agent_max_radius_quantiles_m":{
                    str(q):float(torch.quantile(torch.as_tensor([
                        max((sum(position[world][agent][axis] ** 2 for axis in (0,1))) ** .5
                            for position in [row["positions"] for row in trajectory])
                        for world in range(args.num_worlds) for agent in range(agents)
                    ]),q)) for q in (0.,.1,.25,.5,.75,.9,1.)},
                "wall_seconds":time.monotonic()-started},collision_events=collision_events,
            trajectory_samples=trajectory,coverage_diagnostics=coverage_report,
            per_agent_metrics=per_agent.report())
        exit_code=0
    except BaseException:
        report["exception"]=traceback.format_exc();traceback.print_exc()
    finally:
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=exit_code)


if __name__=="__main__":main()

