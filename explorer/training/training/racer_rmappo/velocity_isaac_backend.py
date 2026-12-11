"""Full-scene Isaac backend for decentralized velocity exploration."""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn.functional as F

from .gpu_exploration_map import GpuObservedSwarmMap, ResponsibilityScheduler
from .gpu_scene_clearance import GpuStaticSceneClearance
from .independent_worlds import IndependentWorldEpisodes, PerWorldSensorHistory
from .isaac_single_env import quaternion_yaw_wxyz
from .isaac_vector_swarm_probe import IsaacVectorSwarmProbe, central_spawn_grid, sector_aligned_spawn_grid
from .planned_scene_layout import make_irregular_layout
from .velocity_exploration_reward import (
    VelocityExplorationReward,
    rvo_predicted_peer_clearance,
)
from .velocity_observation import VelocityObservationBuilder
from .velocity_reference import reference_mode
from .velocity_exploration_contract import policy_clock_steps
from .coverage_completion import CoverageCompletion, FirstCoverageMilestones


def scale_velocity_action(action: torch.Tensor, vehicle: Mapping[str, object]) -> torch.Tensor:
    """Map normalized actions to the configured conservative velocity envelope."""
    bounded = torch.as_tensor(action, dtype=torch.float32).clamp(-1.0, 1.0)
    scaled = bounded.clone()
    forward = float(vehicle["max_speed_mps"])
    reverse = float(vehicle["max_reverse_speed_mps"])
    lateral = float(vehicle["max_lateral_speed_mps"])
    scaled[..., 0] = torch.where(
        bounded[..., 0] >= 0.0, bounded[..., 0] * forward, bounded[..., 0] * reverse
    )
    scaled[..., 1] = bounded[..., 1] * lateral
    horizontal_norm = torch.linalg.vector_norm(scaled[..., :2], dim=-1, keepdim=True)
    scaled[..., :2] *= (forward / horizontal_norm.clamp_min(1.0e-9)).clamp(max=1.0)
    scaled[..., 2] *= float(vehicle["max_vertical_speed_mps"])
    scaled[..., 3] *= float(vehicle["max_yaw_rate_rps"])
    return scaled


def layout_obstacles(layout_config: Mapping[str, object], seed: int) -> tuple[list[dict], dict]:
    cfg = dict(layout_config)
    cfg["seed"] = int(seed)
    layout = make_irregular_layout(cfg)
    obstacles = []
    for index, house in enumerate(layout["buildings"]):
        obstacles.append({
            "name": f"house_{index:03d}", "shape": "box",
            "position_m": [house["x"], house["y"], house["eaves"] * 0.5],
            "size_m": [house["width"], house["depth"], house["eaves"]],
            "yaw_rad": math.radians(float(house["yaw_deg"])),
        })
    for index, tree in enumerate(layout["trees"]):
        obstacles.append({
            "name": f"tree_{index:03d}", "shape": "cylinder",
            "position_m": [tree["x"], tree["y"], tree["height"] * 0.5],
            "size_m": [2.0 * tree["radius"], 2.0 * tree["radius"], tree["height"]],
        })
    for index, wall in enumerate(layout["walls"]):
        obstacles.append({
            "name": f"wall_{index:03d}", "shape": "box",
            "position_m": [wall["x"], wall["y"], wall["height"] * 0.5],
            "size_m": [wall["width"], wall["depth"], wall["height"]],
            "yaw_rad": math.radians(float(wall["yaw_deg"])),
        })
    return obstacles, layout["geometry_checks"]


class VelocityExplorationIsaacBackend:
    """Independent worlds, each containing one complete cooperating swarm."""

    survivors = None  # Opt-in only; also safe for lightweight diagnostic instances.

    def __init__(self, experiment, isaac, layout, vehicle_limits, *, num_worlds: int = 4,
                 reference_factory=None) -> None:
        self.cfg, self.isaac_cfg = experiment, isaac
        from .mid360_contract import uses_mid360, validate_mid360
        validate_mid360(experiment)
        self.is_lidar = uses_mid360(experiment)
        if self.is_lidar and isaac.get('lidar') != experiment['perception']:
            raise ValueError('native lidar calibration differs from experiment')
        from .velocity_timing import validate_native_timing
        validate_native_timing(isaac, experiment['timing'])
        # 2026-10-16: checkpoint identity includes the independently loaded physics config.
        from .flight_model import flight_model_contract
        self.flight_model_contract = flight_model_contract(isaac)
        self.num_worlds = int(num_worlds)
        self.num_agents = int(experiment["scenario"]["agents_per_world"])
        self.device = torch.device(experiment["training"]["device"])
        self.layouts, self.layout_checks = [], []
        base_seed = int(layout["seed"])
        for world in range(self.num_worlds):
            obstacles, checks = layout_obstacles(layout, base_seed + world * 1009)
            if not checks["passed"]:
                raise RuntimeError(f"invalid generated layout for world {world}: {checks}")
            self.layouts.append(obstacles)
            self.layout_checks.append(checks)
        spawn = central_spawn_grid(self.num_agents, spacing_m=2.0, altitude_m=1.5)
        spawn_yaws = None
        if experiment['scenario'].get('spawn_heading', 'zero') == 'responsibility_outward':
            spawn, spawn_yaws = sector_aligned_spawn_grid(self.num_agents, spacing_m=2., altitude_m=1.5)
        self.probe = IsaacVectorSwarmProbe(
            isaac,
            vehicle_limits,
            self.num_worlds,
            spawn,
            spacing_m=(max(experiment['scenario']['size_m'][:2])+2*experiment['perception']['max_range_m']+10
                       if self.is_lidar else 180.0),
            world_obstacles=self.layouts,
            enable_depth=True,
            depth_backend='mid360' if self.is_lidar else 'raycast',
            spawn_yaws=spawn_yaws,
        )
        mapping = experiment["mapping"]
        self.pedestrians = self.dynamic_perception = None
        if experiment.get('dynamic_pedestrians', {}).get('enabled', False):
            from .pedestrian_scene import PedestrianScene
            from .pedestrian_perception import PedestrianPerception
            settings = experiment['dynamic_pedestrians']
            self.pedestrians = PedestrianScene(settings, self.layouts, experiment['scenario']['size_m'],
                                               spawn, device=self.device)
            self.probe.depth.people = self.pedestrians
            self.pedestrians.attach_visuals(self.probe.origins)
            self.dynamic_perception = PedestrianPerception(settings['perception'], self.num_worlds,
                                                            self.num_agents, device=self.device)
        self.mapper = GpuObservedSwarmMap(
            self.num_worlds,
            self.num_agents,
            isaac['lidar'] if self.is_lidar else isaac["camera"],
            size_m=experiment["scenario"]["size_m"],
            resolution_m=mapping["resolution_m"],
            pixel_stride=mapping["depth_pixel_stride"],
            free_evidence=mapping["evidence_free"],
            occupied_evidence=mapping["evidence_occupied"],
            evidence_limit=mapping["evidence_limit"],
            responsibility_layout=mapping.get("responsibility_layout", "grid"),
            responsibility_grid=mapping.get("responsibility_grid", (4, 4)),
            responsibility_regions=mapping.get("responsibility_regions", self.num_agents),
            responsibility_reference_radius_m=mapping.get(
                "responsibility_reference_radius_m"
            ),
            responsibility_coverage_mode=mapping.get(
                "responsibility_coverage_mode", "voxel_volume"
            ),
            hit_surface_epsilon_m=mapping.get('hit_surface_epsilon_m', 0.0),
            device=self.device,
        )
        self.scheduler = ResponsibilityScheduler(
            self.num_worlds,
            agents=self.num_agents,
            completion_threshold=mapping["region_completion_fraction"],
            region_centers_xy=self.mapper.region_centers_xy,
            device=self.device,
        )
        actor_width, actor_height = (experiment['perception']['actor_image_size'] if self.is_lidar
                                     else experiment["camera"]["actor_resize"])
        self.volume_reference = None
        self._volume_metrics = None
        if mapping.get('evaluation_coverage_metric') == 'explorable_free_volume_v1':
            from .explorable_volume import ExplorableVolumeReference
            self.volume_reference = ExplorableVolumeReference(self.mapper, self.layouts)
        self.region_area_weights = torch.bincount(
            self.mapper.region_ids[0].long().flatten(), minlength=self.num_agents
        ).float()
        self.region_area_weights /= self.region_area_weights.sum()
        from .mid360_sensor import LidarSensorHistory
        history_type = LidarSensorHistory if self.is_lidar else PerWorldSensorHistory
        self.sensor_age = torch.zeros(self.num_worlds, device=self.device)
        self._lidar_map_changed = False
        self.history = history_type(
            self.num_worlds, self.num_agents, experiment["observation"]["depth_frame_stack"],
            actor_height, actor_width, device=self.device,
        )
        self.episodes = IndependentWorldEpisodes(
            self.num_worlds, self.num_agents, experiment["timing"]["episode_steps"], device=self.device
        )
        self.clearance = GpuStaticSceneClearance(
            self.layouts, experiment["vehicle"]["dimensions_m"], device=self.device
        )
        self.viewpoint_reference = None
        boundary_margin=float(isaac['control'].get('reference_boundary_margin_m',1.))
        self.flight_lower=torch.as_tensor(isaac['scene']['flight_bounds_min_m'],device=self.device)+boundary_margin
        self.flight_upper=torch.as_tensor(isaac['scene']['flight_bounds_max_m'],device=self.device)-boundary_margin
        if reference_factory is not None:
            self.viewpoint_reference = reference_factory(self.mapper, (self.flight_lower, self.flight_upper))
        elif reference_mode(experiment) in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3'):
            from .observed_viewpoint_reference import ObservedViewpointReference,ObservedViewpointReferenceV2
            from .observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3
            reference_cls={'observed_viewpoint_pose_v1':ObservedViewpointReference,
                           'observed_viewpoint_pose_v2':ObservedViewpointReferenceV2,
                           'observed_viewpoint_pose_v3':ObservedViewpointReferenceV3}[reference_mode(experiment)]
            kwargs=({'flight_bounds':(self.flight_lower,self.flight_upper)} if reference_mode(experiment)!='observed_viewpoint_pose_v1' else {})
            self.viewpoint_reference = reference_cls(self.mapper, experiment['vehicle'],
                policy_hz=experiment['timing']['policy_hz'], settings=mapping.get('viewpoint_reference'),**kwargs)
        self.patch_cleanup=None
        from .large_patch_cleanup import cleanup_settings,LargePatchCleanup
        cleanup_cfg=cleanup_settings(mapping)
        if cleanup_cfg['enabled']:
            self.patch_cleanup=LargePatchCleanup(self.mapper,cleanup_cfg,policy_hz=experiment['timing']['policy_hz'])
            self.viewpoint_reference.cleanup=self.patch_cleanup
        self.observations = VelocityObservationBuilder(
            self.mapper,
            self.scheduler,
            communication_radius_m=experiment["observation"]["communication_radius_m"],
            local_shape_zyx=experiment["observation"]["local_map_shape_zyx"],
            episode_steps=policy_clock_steps(experiment['timing']),
            predictive_peer_horizon_s=experiment["reward"]["predictive_peer_horizon_s"],
            obstacle_inflation_m=mapping["safety_clearance_m"],
            reference_mode=reference_mode(experiment),
            viewpoint_reference=self.viewpoint_reference,
            flight_bounds=((self.flight_lower,self.flight_upper) if experiment['observation'].get('boundary_features') else None),
            critic_agent_state_dim=experiment['network']['critic_agent_state_dim'],
            critic_state_version=experiment['observation'].get('critic_state_version','legacy_v1'),
        )
        reward_config = dict(experiment["reward"])
        reward_config["max_yaw_rate_rps"] = experiment["vehicle"]["max_yaw_rate_rps"]
        self.reward = VelocityExplorationReward(
            reward_config, experiment["ppo"]["gamma_per_second"]
        )
        self.previous_action = torch.zeros(self.num_worlds, self.num_agents, 4, device=self.device)
        self.home_completed = torch.zeros(
            self.num_worlds, self.num_agents, dtype=torch.bool, device=self.device
        )
        self.team_completed = torch.zeros(self.num_worlds, dtype=torch.bool, device=self.device)
        team_target = mapping.get('team_completion_coverage')
        self.completion = (None if team_target is None else CoverageCompletion(
            self.num_worlds, team_target, experiment.get('completion', {}), device=self.device))
        self.coverage_milestones = (FirstCoverageMilestones(self.num_worlds,
            [threshold for threshold, _ in self.reward.coverage_milestone_specs], device=self.device)
            if self.reward.coverage_milestone_specs else None)
        self.control_steps = 0
        self.last_potential = None
        self.last_metrics = None
        # Optional evaluation-only callback, invoked before selective reset.
        self.diagnostic_observer = None
        self.survivors = None

    def _capture(self, *, fuse: bool, world_mask: torch.Tensor | None = None):
        if self.is_lidar:
            return self._capture_lidar(world_mask)
        raw = self.probe.capture_depth(1)
        axial = raw["distance_to_image_plane"]
        if self.survivors is not None:
            # NaN is an invalid measurement, whereas +inf means clear to max range.
            axial = axial.masked_fill(~self.survivors.alive[..., None, None], float('nan'))
        finite = torch.isfinite(axial)
        normalized = torch.where(finite, axial, torch.full_like(axial, self.mapper.far))
        normalized = (normalized / self.mapper.far).clamp(0.0, 1.0)
        actor_width, actor_height = self.cfg["camera"]["actor_resize"]
        newest = F.interpolate(
            normalized.reshape(self.num_worlds * self.num_agents, 1, *normalized.shape[-2:]),
            size=(actor_height, actor_width), mode="nearest",
        ).reshape(self.num_worlds, self.num_agents, 1, actor_height, actor_width)
        if world_mask is None:
            world_mask = torch.ones(self.num_worlds, dtype=torch.bool, device=self.device)
        self.history.append(newest, world_mask)
        state = self.probe.state(local=True)
        if fuse:
            fusion = self.mapper.fuse(
                axial, state[..., :3], state[..., 3:7],
                active_region_ids=self.scheduler.active_region, world_mask=world_mask,
            )
        else:
            fusion = {
                "assigned_new_voxels": torch.zeros(
                    self.num_worlds, self.num_agents, device=self.device
                ),
                "team_unique_new_voxels": torch.zeros(self.num_worlds, device=self.device),
                "assigned_new_columns": torch.zeros(
                    self.num_worlds, self.num_agents, device=self.device
                ),
                "team_unique_new_columns": torch.zeros(self.num_worlds, device=self.device),
                'assigned_new_free_voxels': torch.zeros(self.num_worlds, self.num_agents, device=self.device),
                'team_unique_new_free_voxels': torch.zeros(self.num_worlds, device=self.device),
            }
        return state, fusion

    def _capture_lidar(self, world_mask):
        raw = self.probe.capture_depth(world_mask=world_mask)
        fresh = raw['fresh']
        image, valid, ranges = raw['range_image'], raw['valid_image'], raw['ranges']
        if self.survivors is not None:
            valid = valid & self.survivors.alive[..., None, None]
            ranges = ranges.masked_fill(~self.survivors.alive[..., None], torch.nan)
        self.history.append_scan(image, valid, fresh, poses=raw['frame_pose_local'], times=raw['frame_end_s'])
        self._lidar_now_s = raw['sensor_time_s'].clone()
        self.sensor_age.copy_(raw['frame_age_s'])
        self._lidar_map_changed = bool(fresh.any())
        self._lidar_frame_fresh = fresh.clone()
        if self._lidar_map_changed:
            endpoint_mask = None
            if getattr(self, 'dynamic_perception', None) is not None:
                endpoint_mask = self.dynamic_perception.process(raw, self.mapper.resolution)
            fusion = self.mapper.fuse_lidar(raw['ray_starts_local'], raw['ray_directions'], ranges,
                active_region_ids=self.scheduler.active_region, world_mask=fresh, occupied_endpoints=endpoint_mask)
        else:
            fusion = {key: torch.zeros(self.num_worlds, self.num_agents, device=self.device)
                      for key in ('assigned_new_voxels', 'assigned_new_columns', 'assigned_new_free_voxels')}
            fusion.update({key: torch.zeros(self.num_worlds, device=self.device)
                           for key in ('team_unique_new_voxels', 'team_unique_new_columns', 'team_unique_new_free_voxels')})
        return self.probe.state(local=True), fusion

    def _lidar_diagnostics(self):
        valid = self.history.validity[:, :, -1].bool()
        minimum = (self.history.depth[:, :, -1]*self.mapper.far).masked_fill(~valid, torch.inf).amin((-2,-1))
        any_valid = valid.any(dim=(-2,-1))
        return dict(lidar_frame_fresh=self._lidar_frame_fresh[:,None].expand(-1,self.num_agents).clone(),
                    lidar_frame_age_s=self.sensor_age[:,None].expand(-1,self.num_agents).clone(),
                    lidar_valid_bin_fraction=valid.float().mean((-2,-1)),
                    lidar_has_valid_return=any_valid,
                    # Finite sentinel for JSON; validity flag defines its meaning.
                    lidar_minimum_valid_range_m=torch.where(any_valid,minimum,-1.))

    def _build(self, state):
        result = self.observations.build(
            state, self.history.depth, self.previous_action, self.episodes.steps
        )
        if self.is_lidar:
            # PPO stores this observation after env.step(). A subsequent scan
            # or selective reset must not mutate the input that produced logp.
            result[0]['depth'] = self.history.depth.clone()
            result[0]['range_validity'] = self.history.validity.clone()
            result[0]['sensor_age'] = (self.sensor_age*self.cfg['perception']['scan_hz']).clamp(0, 5)[:, None, None].expand(-1, self.num_agents, 1)/5
            if self.cfg['observation'].get('scan_history_version') == 'relative_pose_time_v3':
                metadata, available = self.history.relative_metadata(state, self._lidar_now_s,
                    distance_scale=self.cfg['perception']['max_range_m'])
                result[0].update(scan_metadata=metadata, scan_available=available)
        if getattr(self, 'dynamic_perception', None) is not None:
            result[0].update(self.dynamic_perception.observation(state, self._lidar_now_s))
        return result

    def reset(self):
        ids = list(range(self.num_worlds))
        self.probe.reset_indices(ids)
        self.mapper.reset_indices(ids)
        self.scheduler.reset_indices(ids)
        self.history.reset_indices(ids)
        if getattr(self, 'dynamic_perception', None) is not None:
            self.dynamic_perception.reset_indices(ids)
        self.episodes.steps.zero_()
        self.previous_action.zero_()
        self.home_completed.zero_()
        self.team_completed.zero_()
        if self.completion is not None:
            self.completion.reset_indices(ids)
        if self.coverage_milestones is not None:
            self.coverage_milestones.reset_indices(ids)
        if self.viewpoint_reference is not None:
            self.viewpoint_reference.reset_indices(ids)
        if self.patch_cleanup is not None:self.patch_cleanup.reset_indices(ids)
        self._volume_metrics = None
        state, _ = self._capture(fuse=True)
        if self.viewpoint_reference is not None:
            self.viewpoint_reference.update(state,self.scheduler.active_region,self.episodes.steps)
        observation, critic, potential, metrics = self._build(state)
        self.last_potential, self.last_metrics = potential, metrics
        return observation, critic

    def _scale_action(self, action: torch.Tensor) -> torch.Tensor:
        bounded = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        if tuple(bounded.shape) != (self.num_worlds, self.num_agents, 4):
            raise ValueError("policy action must have shape [world,agent,4]")
        return scale_velocity_action(bounded, self.cfg["vehicle"])

    def _reward_coverage_before(self):
        """Read the last map before this action's depth fusion, including after reset."""
        if self.reward.coverage_gain_settings is None:
            return None
        if self.volume_reference is None:
            raise RuntimeError('coverage reward ramp requires a free-volume reference')
        if self._volume_metrics is None:
            self._volume_metrics = self.volume_reference.measure(self.mapper.state)
        return self._volume_metrics['coverage'].clone()

    def _boundary_command_cost(self, state, command_body):
        if not float(self.cfg['reward'].get('boundary_outward_weight',0.)):
            return None
        from .velocity_exploration_reward import boundary_outward_cost
        yaw=quaternion_yaw_wxyz(state[...,3:7]);c,s=torch.cos(yaw),torch.sin(yaw)
        command=torch.stack((c*command_body[...,0]-s*command_body[...,1],
            s*command_body[...,0]+c*command_body[...,1],command_body[...,2]),-1)
        speeds=state.new_tensor([self.cfg['vehicle']['max_speed_mps'],self.cfg['vehicle']['max_speed_mps'],
                                 self.cfg['vehicle']['max_vertical_speed_mps']])
        return boundary_outward_cost(state[...,:3],command,self.flight_lower,self.flight_upper,speeds,
            float(self.cfg['reward'].get('boundary_penalty_margin_m',2.)))

    def _world_failure_masks(self, physical):
        if self.survivors is None:
            return physical['collision'].any(-1), physical['out_of_bounds'].any(-1)
        # A single failure retires one vehicle. The world ends only if none remain.
        return ~self.survivors.alive.any(-1), torch.zeros(
            self.num_worlds, dtype=torch.bool, device=self.device)

    def step(self, action: torch.Tensor):
        if self.last_potential is None:
            raise RuntimeError("call reset before step")
        team_coverage_before = self._reward_coverage_before()
        # Observation history may be updated before reward composition. Keep
        # the previous command independent so the smoothness term sees a delta.
        previous_action_for_reward = self.previous_action.clone()
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if self.survivors is not None:
            action = action.masked_fill(~self.survivors.alive[..., None], 0.)
            self.survivors.elapsed_s = (self.episodes.steps + 1) / float(self.cfg['timing']['policy_hz'])
        command_body = self._scale_action(action)
        physical = self.probe.step_velocity(command_body)
        self.control_steps += 1
        fuse = self.control_steps % int(round(
            self.cfg["timing"]["policy_hz"] / self.cfg["timing"]["map_fusion_hz"]
        )) == 0
        state, fusion = self._capture(fuse=fuse)
        yaw = quaternion_yaw_wxyz(state[..., 3:7])
        # Use the midpoint heading over the first short prediction segment so
        # a simultaneous yaw command is reflected in the velocity obstacle.
        prediction_yaw = yaw + 0.5 * float(
            self.cfg["reward"].get("rvo_command_delay_s", 0.5)
        ) * command_body[..., 3]
        cosine, sine = torch.cos(prediction_yaw), torch.sin(prediction_yaw)
        command_world_xy = torch.stack(
            (
                cosine * command_body[..., 0] - sine * command_body[..., 1],
                sine * command_body[..., 0] + cosine * command_body[..., 1],
            ),
            dim=-1,
        )
        rvo_peer_clearance = rvo_predicted_peer_clearance(
            state[..., :3],
            state[..., 7:10],
            command_world_xy,
            tuple(float(v) for v in self.cfg["vehicle"]["dimensions_m"]),
            horizon_s=float(self.cfg["reward"].get("rvo_peer_horizon_s", 5.0)),
            command_delay_s=float(self.cfg["reward"].get("rvo_command_delay_s", 0.5)),
            agent_alive=None if self.survivors is None else self.survivors.alive,
        )
        action_obstacle_weight = float(
            self.cfg["reward"].get("action_conditioned_obstacle_weight", 0.0)
        )
        action_obstacle_clearance = None
        if action_obstacle_weight > 0.0:
            command_world_velocity = torch.cat(
                (command_world_xy, command_body[..., 2:3]), dim=-1
            )
            action_obstacle_clearance = self.clearance.predictive_command_surface_gap(
                state[..., :3], state[..., 7:10], command_world_velocity,
                command_delay_s=float(self.cfg["reward"].get("rvo_command_delay_s", 0.5)),
                horizon_s=float(self.cfg["reward"]["action_conditioned_obstacle_horizon_s"]),
                samples=int(self.cfg["reward"]["action_conditioned_obstacle_samples"]),
            )
        coverage = self.mapper.region_coverage()
        online_coverage = coverage
        home_coverage = coverage[
            torch.arange(self.num_worlds, device=self.device)[:, None], self.scheduler.home_region
        ]
        home_now = home_coverage >= self.scheduler.completion_threshold
        home_just_completed = home_now & ~self.home_completed
        self.home_completed |= home_now
        whole_map_coverage = (coverage * self.region_area_weights).sum(-1)
        online_home_coverage = home_coverage
        if self.volume_reference is not None:
            if fuse or self._lidar_map_changed or self._volume_metrics is None:
                self._volume_metrics = self.volume_reference.measure(self.mapper.state)
            coverage = self._volume_metrics['region_coverage']
            home_coverage = coverage[
                torch.arange(self.num_worlds, device=self.device)[:,None], self.scheduler.home_region]
            whole_map_coverage = self._volume_metrics['coverage']
        team_target = self.cfg['mapping'].get('team_completion_coverage')
        collision_world, out_of_bounds_world = self._world_failure_masks(physical)
        agents_failed = self.survivors is not None and bool(self.survivors.newly_failed.any())
        if agents_failed:
            self.scheduler.update(online_coverage, state[..., :3])
            if self.patch_cleanup is not None:
                for w,a in torch.nonzero(self.survivors.newly_failed, as_tuple=False).tolist():
                    self.patch_cleanup.retire(w,a,int(self.episodes.steps[w])+1,1)
        scheduler_interval = int(round(self.cfg['timing']['policy_hz']/self.cfg['timing']['scheduler_hz']))
        if self.patch_cleanup is not None and self.control_steps%scheduler_interval==0:
            self.patch_cleanup.update(state,self.episodes.steps+1,
                world_mask=~(collision_world|out_of_bounds_world))
        intermediate_milestones = (None if self.coverage_milestones is None else
            self.coverage_milestones.advance(whole_map_coverage, ~(collision_world | out_of_bounds_world)))
        team_now = (home_now.all(dim=-1) if team_target is None else
                    whole_map_coverage >= float(team_target))
        completion_result = None
        if self.completion is not None:
            completion_result = self.completion.advance(
                whole_map_coverage,
                (self.episodes.steps + 1) / float(self.cfg['timing']['policy_hz']),
                ~(collision_world | out_of_bounds_world),
                self.episodes.steps + 1 >= self.episodes.episode_steps,
                cleanup_active=(None if self.patch_cleanup is None else self.patch_cleanup.completion_guard()))
            team_now = completion_result['success']
        team_now &= ~(collision_world | out_of_bounds_world)
        team_just_completed = team_now & ~self.team_completed
        self.team_completed |= team_now
        scheduler_interval = int(round(
            self.cfg["timing"]["policy_hz"] / self.cfg["timing"]["scheduler_hz"]
        ))
        if self.viewpoint_reference is None and (self.control_steps % scheduler_interval == 0 or bool(home_just_completed.any())):
            self.scheduler.update(online_coverage, state[..., :3])
        if self.viewpoint_reference is not None:
            self.previous_action.copy_(action)
        observation, critic, potential_after, metrics = self._build(state)
        collision_world, out_of_bounds_world = self._world_failure_masks(physical)
        terminated_world = collision_world | out_of_bounds_world | team_now
        terminated_agents = terminated_world[:, None].expand(-1, self.num_agents)
        if self.survivors is not None:
            terminated_agents = terminated_agents | self.survivors.newly_failed
        reward, components = self.reward.transition(
            team_coverage_before=team_coverage_before,
            assigned_new_voxels=fusion["assigned_new_voxels"],
            team_unique_new_voxels=(fusion["team_unique_new_voxels"] / self.num_agents)[:, None].expand(-1, self.num_agents),
            assigned_new_area_m2=fusion['assigned_new_columns'] * self.mapper.resolution ** 2,
            team_unique_new_area_m2=(fusion['team_unique_new_columns'] * self.mapper.resolution ** 2
                                     / self.num_agents)[:, None].expand(-1, self.num_agents),
            assigned_new_free_volume_m3=fusion['assigned_new_free_voxels'] * self.mapper.resolution ** 3,
            team_unique_new_free_volume_m3=(fusion['team_unique_new_free_voxels'] * self.mapper.resolution ** 3
                                           / self.num_agents)[:,None].expand(-1,self.num_agents),
            obstacle_clearance_m=self.clearance.surface_gap(state[..., :3]),
            predicted_obstacle_clearance_m=self.clearance.predictive_surface_gap(
                state[..., :3], state[..., 7:10],
                horizon_s=self.cfg["reward"]["predictive_obstacle_horizon_s"],
                samples=self.cfg["reward"]["predictive_obstacle_samples"],
            ),
            nearest_peer_center_distance_m=metrics["nearest_peer_center_distance_m"],
            action=action,
            previous_action=previous_action_for_reward,
            potential_before=self.last_potential,
            potential_after=potential_after,
            elapsed_seconds=1.0 / float(self.cfg["timing"]["policy_hz"]),
            collision=(collision_world[:, None].expand(-1, self.num_agents) if self.survivors is None
                       else physical['collision']),
            out_of_bounds=(out_of_bounds_world[:, None].expand(-1, self.num_agents) if self.survivors is None
                           else physical['out_of_bounds']),
            terminated=terminated_agents,
            home_region_just_completed=home_just_completed,
            team_completed=team_just_completed[:, None].expand(-1, self.num_agents),
            team_target_first_reached=(None if completion_result is None else
                completion_result['first_target'][:, None].expand(-1, self.num_agents)),
            team_completion_quality=(None if completion_result is None else
                completion_result['quality'][:, None].expand(-1, self.num_agents)),
            team_coverage_milestones_first_reached=(None if intermediate_milestones is None else
                intermediate_milestones[:, None, :].expand(-1, self.num_agents, -1)),
            predicted_nearest_peer_center_distance_m=metrics[
                "predicted_nearest_peer_center_distance_m"
            ],
            rvo_predicted_peer_clearance_m=rvo_peer_clearance,
            action_conditioned_obstacle_clearance_m=action_obstacle_clearance,
            boundary_command_cost=self._boundary_command_cost(state,command_body),
        )
        dynamic_gap = None
        if getattr(self, 'pedestrians', None) is not None:
            command_world = torch.cat((command_world_xy, command_body[..., 2:3]), -1)
            near, risk, dynamic_gap = self.pedestrians.risks(state, self._lidar_now_s, command_world,
                                                           self.cfg['vehicle']['dimensions_m'])
            settings = self.cfg['dynamic_pedestrians']
            # Match existing per-control-step cost units; components are unscaled.
            scale = self.cfg['reward']['total_scale']
            components['dynamic_near'] = -settings['near_weight']*near
            components['dynamic_ttc'] = -settings['ttc_weight']*risk
            reward = reward+scale*(components['dynamic_near']+components['dynamic_ttc'])
        self.previous_action.copy_(action)
        if self.survivors is not None:
            rewarded = self.survivors.alive | self.survivors.newly_failed
            reward = reward * rewarded
            components = {key: value * rewarded for key,value in components.items()}
        terminated, truncated = self.episodes.advance(terminated_world)
        done = terminated | truncated
        info = {
            "reward_components": components,
            "collision": physical["collision"],
            "out_of_bounds": physical["out_of_bounds"],
            "coverage": coverage,
            "whole_map_coverage": whole_map_coverage,
            "home_coverage": home_coverage,
            'online_region_coverage': online_coverage,
            'online_home_coverage': online_home_coverage,
            "team_completed": team_now,
            "episode_steps": self.episodes.steps.clone(),
            "episode_ids": self.episodes.episode_ids.clone(),
            "obstacle_clearance_m": self.clearance.surface_gap(state[..., :3]),
            "nearest_peer_center_distance_m": metrics["nearest_peer_center_distance_m"],
            "max_contact_force_n": physical["max_contact_force_n"],
            "assigned_new_voxels": fusion["assigned_new_voxels"],
            "team_unique_new_voxels": fusion["team_unique_new_voxels"],
            "assigned_new_columns": fusion["assigned_new_columns"],
            "team_unique_new_columns": fusion["team_unique_new_columns"],
            'team_unique_new_free_voxels': fusion['team_unique_new_free_voxels'],
            'assigned_new_free_voxels': fusion['assigned_new_free_voxels'],
            "position_local": state[..., :3].clone(),
            "orientation_wxyz": state[..., 3:7].clone(),
            "velocity_local": state[..., 7:10].clone(),
            "body_velocity_local_mps": torch.cat(
                (
                    torch.stack(
                        (
                            torch.cos(yaw) * state[..., 7] + torch.sin(yaw) * state[..., 8],
                            -torch.sin(yaw) * state[..., 7] + torch.cos(yaw) * state[..., 8],
                        ),
                        dim=-1,
                    ),
                    state[..., 9:10],
                ),
                dim=-1,
            ).clone(),
            "command_body_velocity_mps": command_body[..., :3].clone(),
            "command_yaw_rate_rps": command_body[..., 3].clone(),
            "applied_world_velocity_mps": physical['applied_world_velocity'].clone(),
            "horizontal_geofence_margin_m": torch.minimum(
                state[..., :2] - state.new_tensor(self.isaac_cfg['scene']['flight_bounds_min_m'][:2])
                - float(self.isaac_cfg['control'].get('reference_boundary_margin_m', 1.0)),
                state.new_tensor(self.isaac_cfg['scene']['flight_bounds_max_m'][:2]) - state[..., :2]
                - float(self.isaac_cfg['control'].get('reference_boundary_margin_m', 1.0)),
            ).amin(dim=-1),
            "measured_yaw_rate_rps": state[..., 12].clone(),
            "rvo_predicted_peer_clearance_m": rvo_peer_clearance.clone(),
            "minimum_depth_m": (
                self.history.depth[:, :, -1].amin(dim=(-2, -1)) * self.mapper.far
            ).clone(),
            "local_inflated_obstacle_fraction": observation["local_map"][:, :, 2].mean(
                dim=(-3, -2, -1)
            ).clone(),
            "active_region": self.scheduler.active_region.clone(),
            "supporting": self.scheduler.supporting.clone(),
            "terminated": terminated,
            "truncated": truncated,
        }
        if self.is_lidar:
            info.update(self._lidar_diagnostics())
            info['lidar_visibility_score'] = metrics['visibility_score'].clone()
        if team_coverage_before is not None:
            from .coverage_information_gain import coverage_information_gain_multiplier
            info['team_coverage_before'] = team_coverage_before
            info['information_gain_multiplier'] = coverage_information_gain_multiplier(
                team_coverage_before, self.reward.coverage_gain_settings)
        if self.patch_cleanup is not None:info.update(self.patch_cleanup.info(self.episodes.steps))
        if self.survivors is not None:
            info.update(agent_alive=self.survivors.alive.clone(),
                        newly_failed=self.survivors.newly_failed.clone(),
                        failure_time_s=self.survivors.failure_time_s.clone(),
                        fault_state=self.survivors.failed_state.clone(),
                        fault_nearest_peer_center_distance_m=self.survivors.failure_peer_distance.clone(),
                        region_owner=self.scheduler.region_owner.clone(),
                        all_agents_lost=~self.survivors.alive.any(-1))
        if self.viewpoint_reference is not None:
            reference=self.viewpoint_reference
            info.update(reference_position_local=reference.positions.clone(),
                        reference_yaw_rad=reference.yaws.clone(),reference_is_viewpoint=reference.valid.clone(),
                        reference_expected_gain=reference.expected_gain.clone(),reference_generation=reference.generation.clone())
            if hasattr(reference,'kind'):
                info.update(reference_kind=reference.kind.clone(),reference_realized_gain=reference.realized_gain.clone(),
                    reference_global_destination=reference.destination.clone(),reference_failed_assignments=reference.failed_assignments.clone(),
                    reference_transfer_assignments=reference.transfer_assignments.clone())
            if hasattr(reference,'destination_started'):
                active=reference.destination_valid&(reference.kind==2)
                age=(self.episodes.steps[:,None]-reference.destination_started)/reference.hz
                stagnation=(self.episodes.steps[:,None]-reference.destination_progress_step)/reference.hz
                info.update(reference_destination_age_s=torch.where(active,age,0.).clone(),
                    reference_destination_stagnation_s=torch.where(active,stagnation,0.).clone(),
                    reference_destination_route_m=torch.where(active&torch.isfinite(reference.destination_best_route_m),
                        reference.destination_best_route_m,0.).clone(),
                    reference_destination_retired=reference.destination_retired.clone(),
                    reference_destination_retire_reason=reference.destination_retire_reason.clone(),
                    reference_destination_failures=reference.destination_failures.clone())
            reference.accumulated_volume += fusion['assigned_new_free_voxels']*self.mapper.resolution**3
            before_generation=reference.generation.clone()
            if self.control_steps % scheduler_interval == 0 or bool(home_just_completed.any()) or agents_failed:
                before_regions=self.scheduler.active_region.clone()
                self.scheduler.update(online_coverage,state[...,:3])
                if self.patch_cleanup is not None:
                    active=self.patch_cleanup.active&~done[:,None]
                    self.scheduler.active_region[active]=self.patch_cleanup.region[active]
                    self.scheduler.supporting[active]=(self.scheduler.active_region!=self.scheduler.home_region)[active]
                changed=reference.update(state,self.scheduler.active_region,self.episodes.steps,world_mask=~done)
                if changed or not torch.equal(before_regions,self.scheduler.active_region):
                    # The action is paid against its OLD held pose. New pose/task
                    # starts the next transition without a target-switch bonus.
                    observation,critic,potential_next,metrics_next=self._build(state)
                else:
                    potential_next,metrics_next=potential_after,metrics
            else:
                potential_next,metrics_next=potential_after,metrics
            info['reference_switched']=reference.generation!=before_generation
        if action_obstacle_clearance is not None:
            info["action_conditioned_obstacle_clearance_m"] = action_obstacle_clearance.clone()
        if completion_result is not None:
            info['completion_finish_code'] = completion_result['finish_code'].clone()
            info['first_target_time_s'] = self.completion.first_target_s.clone()
        if intermediate_milestones is not None:
            info['coverage_milestones_first_reached'] = intermediate_milestones.clone()
            info['coverage_milestone_thresholds'] = self.coverage_milestones.thresholds
        if self.volume_reference is not None:
            info['volume_metrics'] = self._volume_metrics
        if getattr(self, 'dynamic_perception', None) is not None:
            info['dynamic_detection_count'] = self.dynamic_perception.diagnostics[..., 0].clone()
            info['dynamic_track_count'] = self.dynamic_perception.diagnostics[..., 1].clone()
            info['static_endpoint_withheld_fraction'] = self.dynamic_perception.diagnostics[..., 2].clone()
            info['dynamic_surface_gap_m'] = dynamic_gap
            info['dynamic_collision'] = physical['dynamic_collision']
        if self.diagnostic_observer is not None:
            self.diagnostic_observer(self.mapper, info)
        done_ids = torch.nonzero(done, as_tuple=True)[0].tolist()
        self.last_potential, self.last_metrics = ((potential_next,metrics_next) if self.viewpoint_reference is not None
                                                  else (potential_after,metrics))
        if done_ids:
            self.probe.reset_indices(done_ids)
            self.mapper.reset_indices(done_ids)
            self.scheduler.reset_indices(done_ids)
            self.history.reset_indices(done_ids)
            if getattr(self, 'dynamic_perception', None) is not None:
                self.dynamic_perception.reset_indices(done_ids)
            self.episodes.reset_indices(done_ids)
            self.previous_action[done_ids] = 0.0
            self.home_completed[done_ids] = False
            self.team_completed[done_ids] = False
            if self.completion is not None:
                self.completion.reset_indices(done_ids)
            if self.coverage_milestones is not None:
                self.coverage_milestones.reset_indices(done_ids)
            if self.viewpoint_reference is not None:
                self.viewpoint_reference.reset_indices(done_ids)
            if self.patch_cleanup is not None:self.patch_cleanup.reset_indices(done_ids)
            self._volume_metrics = None
            mask = torch.zeros(self.num_worlds, dtype=torch.bool, device=self.device)
            mask[done_ids] = True
            reset_state, _ = self._capture(fuse=True, world_mask=mask)
            if self.viewpoint_reference is not None:
                self.viewpoint_reference.update(reset_state,self.scheduler.active_region,self.episodes.steps,world_mask=mask)
            observation, critic, reset_potential, reset_metrics = self._build(reset_state)
            fields = ("region_distance_m", "assigned_coverage", "visible_unknown_fraction", "reference_yaw_error_rad")
            for field in fields:
                getattr(self.last_potential, field)[done_ids] = getattr(reset_potential, field)[done_ids]
            if self.last_potential.reference_height_error_m is not None:
                self.last_potential.reference_height_error_m[done_ids] = reset_potential.reference_height_error_m[done_ids]
            for field in ('translation_yaw_error_rad','reference_forward_gate'):
                if getattr(self.last_potential,field) is not None:
                    getattr(self.last_potential,field)[done_ids]=getattr(reset_potential,field)[done_ids]
            self.last_metrics = reset_metrics
        return observation, critic, reward, done, info

    def close(self):
        self.probe.close()


def make_velocity_backend(experiment, isaac, layout, vehicle_limits, *, num_worlds=4, training=False):
    """Keep legacy runs intact; student evaluation never constructs its teacher."""
    from .learned_viewpoint import is_student_policy
    if is_student_policy(experiment):
        from .student_viewpoint_backend import StudentViewpointIsaacBackend
        return StudentViewpointIsaacBackend(experiment, isaac, layout, vehicle_limits,
                                           num_worlds=num_worlds, training=training)
    return VelocityExplorationIsaacBackend(experiment, isaac, layout, vehicle_limits,
                                           num_worlds=num_worlds)

