"""Observed-map-only actor inputs and centralized training state."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .gpu_exploration_map import FREE, OCCUPIED, UNKNOWN, GpuObservedSwarmMap, ResponsibilityScheduler
from .isaac_single_env import quaternion_yaw_wxyz
from .velocity_exploration_reward import ExplorationPotentialState
from .velocity_reference import validate_reference_mode


def _world_to_body_xy(vectors: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    return torch.stack(
        (cosine * vectors[..., 0] + sine * vectors[..., 1],
         -sine * vectors[..., 0] + cosine * vectors[..., 1]),
        dim=-1,
    )


class VelocityObservationBuilder:
    def __init__(
        self,
        mapper: GpuObservedSwarmMap,
        scheduler: ResponsibilityScheduler,
        *,
        communication_radius_m: float = 30.0,
        local_shape_zyx=(8, 32, 32),
        episode_steps: int = 1800,
        predictive_peer_horizon_s: float = 1.5,
        obstacle_inflation_m: float = 1.0,
        reference_mode: str = "frontier_centroid_v1",
        viewpoint_reference=None,
        flight_bounds=None,
        critic_agent_state_dim=None,
        critic_state_version='legacy_v1',
    ) -> None:
        self.mapper, self.scheduler = mapper, scheduler
        self.worlds, self.agents = mapper.worlds, mapper.agents
        self.device = mapper.device
        self.communication_radius = float(communication_radius_m)
        self.local_shape = tuple(int(v) for v in local_shape_zyx)
        self.episode_steps = int(episode_steps)
        self.predictive_peer_horizon = float(predictive_peer_horizon_s)
        self.obstacle_inflation = float(obstacle_inflation_m)
        self.reference_mode = validate_reference_mode(reference_mode)
        self.viewpoint_reference = viewpoint_reference
        self.flight_bounds=flight_bounds
        self.critic_agent_state_dim=int(critic_agent_state_dim or (40 if flight_bounds is not None else 32))
        self.critic_state_version=str(critic_state_version)
        self.lidar_visibility = None
        if getattr(mapper,'is_lidar',False):
            from .lidar_map_visibility import LidarMapVisibility
            self.lidar_visibility = LidarMapVisibility(mapper,mapper.camera['map_ray_scoring'])
        if self.critic_state_version not in ('legacy_v1','normalized_position_v2'):
            raise ValueError('unknown critic state version')
        if self.reference_mode in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3','learned_viewpoint_pose_v1') and viewpoint_reference is None:
            raise ValueError('observed viewpoint reference provider required')
        if (
            self.communication_radius <= 0.0
            or self.episode_steps < 1
            or self.predictive_peer_horizon <= 0.0
            or self.obstacle_inflation < 0.0
        ):
            raise ValueError("invalid observation timing/range")
        self.region_centers = mapper.region_centers_xy
        self.agent_alive = None  # Optional evaluation-only fault mask; policy width is unchanged.
        self.num_regions = mapper.num_regions
        if self.num_regions != self.agents:
            raise ValueError("velocity exploration requires one responsibility region per agent")

    def _reference_points(self, frontier: torch.Tensor) -> torch.Tensor:
        """Soft direction cue; neither a feasible viewpoint nor an executed goal."""
        if self.reference_mode in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3','learned_viewpoint_pose_v1'):
            return self.viewpoint_reference.positions.clone()
        if self.reference_mode == "region_bearing_v1":
            # Region geometry is known by the scheduler. No unknown obstacle
            # geometry, local viewpoint choice or path is supplied to PPO.
            return self.region_centers[None].expand(self.worlds, -1, -1).clone()
        z, y, x = self.mapper.shape_zyx
        x_coord = self.mapper.origin_xyz[0] + (torch.arange(x, device=self.device) + 0.5) * self.mapper.resolution
        y_coord = self.mapper.origin_xyz[1] + (torch.arange(y, device=self.device) + 0.5) * self.mapper.resolution
        yy, xx = torch.meshgrid(y_coord, x_coord, indexing="ij")
        region_xy = self.mapper.region_ids[0].to(torch.long)
        if self.reference_mode == 'frontier_centroid_xyz_v1':
            z_coord = self.mapper.origin_xyz[2] + (torch.arange(z, device=self.device) + .5) * self.mapper.resolution
            references = torch.cat((self.region_centers, torch.full(
                (self.num_regions, 1), 2.5, device=self.device)), -1)[None].expand(self.worlds,-1,-1).clone()
            counts_xy = frontier.sum(1).float()
            for region in range(self.num_regions):
                mask = region_xy == region
                weights = counts_xy * mask
                total = weights.sum((1,2))
                valid = total > 0
                references[valid,region,0] = (weights*xx).sum((1,2))[valid] / total[valid]
                references[valid,region,1] = (weights*yy).sum((1,2))[valid] / total[valid]
                heights = (frontier & mask[None,None]).sum((2,3)).float()
                references[valid,region,2] = ((heights*z_coord).sum(-1)[valid] / total[valid]).clamp(1.5,3.5)
            return references
        references = self.region_centers[None].expand(self.worlds, -1, -1).clone()
        frontier_xy = frontier.any(dim=1)
        for world in range(self.worlds):
            weights = frontier_xy[world].float()
            counts = torch.bincount(
                region_xy.reshape(-1), weights=weights.reshape(-1), minlength=self.num_regions
            )
            x_sum = torch.bincount(
                region_xy.reshape(-1), weights=(weights * xx).reshape(-1), minlength=self.num_regions
            )
            y_sum = torch.bincount(
                region_xy.reshape(-1), weights=(weights * yy).reshape(-1), minlength=self.num_regions
            )
            valid = counts > 0
            references[world, valid, 0] = x_sum[valid] / counts[valid]
            references[world, valid, 1] = y_sum[valid] / counts[valid]
        return references

    def build(
        self,
        states_local: torch.Tensor,
        depth_history: torch.Tensor,
        previous_action: torch.Tensor,
        episode_steps: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], ExplorationPotentialState, dict[str, torch.Tensor]]:
        state = torch.as_tensor(states_local, dtype=torch.float32, device=self.device)
        action = torch.as_tensor(previous_action, dtype=torch.float32, device=self.device)
        if tuple(state.shape) != (self.worlds, self.agents, 13) or tuple(action.shape) != (self.worlds, self.agents, 4):
            raise ValueError("state/action shape violates velocity observation contract")
        yaw = quaternion_yaw_wxyz(state[..., 3:7])
        local_positions = state[..., :3]
        if self.agent_alive is not None:
            # local_features also rasterizes teammate positions. Move disabled
            # slots outside its grid, so no ghost teammate remains in that CNN channel.
            local_positions = local_positions.masked_fill(~self.agent_alive[..., None], 1.e6)
        local_map = self.mapper.local_features(
            local_positions, yaw, self.scheduler.active_region,
            shape_zyx=self.local_shape,
            obstacle_inflation_m=self.obstacle_inflation,
            flight_bounds=self.flight_bounds,
        )
        coverage = self.mapper.region_coverage()
        frontier = self.mapper.frontier_mask()
        references_by_region = self._reference_points(frontier)
        world_index = torch.arange(self.worlds, device=self.device)[:, None]
        # Viewpoint providers already return one task per agent. Reindexing that
        # tensor by region would send a supporting agent another agent's goal.
        references = (references_by_region if self.viewpoint_reference is not None else
                      references_by_region[world_index, self.scheduler.active_region])
        relative_xy_world = references[..., :2] - state[..., :2]
        height_error = (references[..., 2] - state[..., 2] if references.shape[-1] == 3 else None)
        relative_xy_body = _world_to_body_xy(relative_xy_world, yaw)
        distance = torch.linalg.vector_norm(relative_xy_world, dim=-1)
        travel_yaw = torch.atan2(relative_xy_world[..., 1], relative_xy_world[..., 0])
        reference_yaw = travel_yaw
        translation_yaw_error,forward_gate=None,None
        if self.viewpoint_reference is not None:
            stop_radius=float(self.viewpoint_reference.cfg['reached_distance_m'])
            # Travel toward the position first, then turn to the independent
            # observation yaw. Near the pose, forward style must allow a stop.
            motion=getattr(self.viewpoint_reference,'motion_valid',self.viewpoint_reference.valid)
            reference_yaw=torch.where((distance>stop_radius)&motion,
                                      travel_yaw,self.viewpoint_reference.yaws)
            translation_yaw_error=torch.atan2(torch.sin(travel_yaw-yaw),torch.cos(travel_yaw-yaw))
            forward_gate=((distance-stop_radius)/stop_radius).clamp(0.,1.)*motion
        yaw_error = torch.atan2(torch.sin(reference_yaw - yaw), torch.cos(reference_yaw - yaw))

        body_velocity_xy = _world_to_body_xy(state[..., 7:9], yaw)
        body_velocity = torch.cat((body_velocity_xy, state[..., 9:10]), dim=-1)
        # Duration probes may extend only the environment timeout. Preserve the
        # trained policy clock before that timeout and cap its known input range.
        progress = (
            torch.as_tensor(episode_steps, device=self.device).float() / self.episode_steps
        ).clamp(0.0, 1.0)
        ego = torch.cat(
            (
                body_velocity / torch.tensor([2.0, 2.0, 0.5], device=self.device),
                state[..., 10:13] / 2.0,
                (state[..., 2:3] / 5.0).clamp(0.0, 1.0),
                torch.sin(yaw)[..., None], torch.cos(yaw)[..., None], action,
                depth_history[:, :, -1:].amin(dim=(-2, -1)),
                progress[:, None, None].expand(-1, self.agents, 1),
            ),
            dim=-1,
        )
        if self.flight_bounds is not None:
            lower,upper=(torch.as_tensor(v,device=self.device) for v in self.flight_bounds)
            boundary=torch.stack((state[...,:3]-lower,upper-state[...,:3]),-1).flatten(-2)
            ego=torch.cat((ego,(boundary/10.).clamp(-1.,1.)),-1)
        home_coverage = coverage[world_index, self.scheduler.home_region]
        active_coverage = coverage[world_index, self.scheduler.active_region]
        direction = relative_xy_body / distance[..., None].clamp_min(1.0)
        unknown_fraction = local_map[:, :, 0].mean(dim=(-3, -2, -1))
        task = torch.cat(
            (
                relative_xy_body / 75.0,
                (torch.zeros(self.worlds, self.agents, 1, device=self.device) if height_error is None else
                 height_error[...,None] / 5.),
                torch.sin(yaw_error)[..., None], torch.cos(yaw_error)[..., None],
                home_coverage[..., None], active_coverage[..., None],
                coverage.mean(dim=-1)[:, None, None].expand(-1, self.agents, 1),
                self.scheduler.supporting.float()[..., None], direction,
                unknown_fraction[..., None],
            ),
            dim=-1,
        )

        relative_position = state[:, None, :, :3] - state[:, :, None, :3]
        ego_yaw = yaw[:, :, None].expand(-1, -1, self.agents)
        relative_xy = _world_to_body_xy(relative_position[..., :2], ego_yaw)
        relative_position_body = torch.cat((relative_xy, relative_position[..., 2:3]), dim=-1)
        relative_velocity = state[:, None, :, 7:10] - state[:, :, None, 7:10]
        relative_velocity_xy = _world_to_body_xy(relative_velocity[..., :2], ego_yaw)
        relative_velocity_body = torch.cat((relative_velocity_xy, relative_velocity[..., 2:3]), dim=-1)
        yaw_delta = yaw[:, None, :] - yaw[:, :, None]
        peer_region = self.scheduler.active_region[:, None, :].expand(-1, self.agents, -1)
        peer_coverage = coverage[:, None, :].expand(-1, self.agents, -1).gather(2, peer_region)
        tokens = torch.cat(
            (
                relative_position_body / self.communication_radius,
                relative_velocity_body / 4.0,
                torch.sin(yaw_delta)[..., None], torch.cos(yaw_delta)[..., None],
                (peer_region.float() / max(self.num_regions - 1, 1))[..., None], peer_coverage[..., None],
                self.scheduler.supporting[:, None, :].expand(-1, self.agents, -1).float()[..., None],
            ),
            dim=-1,
        )
        off_diagonal = ~torch.eye(self.agents, dtype=torch.bool, device=self.device)
        neighbors = tokens[:, off_diagonal].reshape(self.worlds, self.agents, self.agents - 1, 11)
        peer_distance = torch.linalg.vector_norm(relative_position, dim=-1)
        relative_speed_sq = relative_velocity.square().sum(dim=-1)
        closest_time = (
            -(relative_position * relative_velocity).sum(dim=-1)
            / relative_speed_sq.clamp_min(1.0e-6)
        ).clamp(0.0, self.predictive_peer_horizon)
        predicted_peer_distance = torch.linalg.vector_norm(
            relative_position + closest_time[..., None] * relative_velocity, dim=-1
        )
        if self.agent_alive is not None:
            pair_alive = self.agent_alive[:, :, None] & self.agent_alive[:, None, :]
            peer_distance = peer_distance.masked_fill(~pair_alive, 1.e6)
            predicted_peer_distance = predicted_peer_distance.masked_fill(~pair_alive, 1.e6)
        valid = (peer_distance <= self.communication_radius) & ~torch.eye(
            self.agents, dtype=torch.bool, device=self.device
        )[None]
        neighbor_valid = valid[:, off_diagonal].reshape(self.worlds, self.agents, self.agents - 1)

        observation = {
            "depth": depth_history,
            "local_map": local_map,
            "ego": ego,
            "task": task,
            "neighbors": neighbors,
            "neighbor_valid": neighbor_valid,
        }
        nearest=(peer_distance+torch.eye(self.agents,device=self.device)[None]*1.0e6).amin(-1)[...,None]
        if self.critic_state_version=='normalized_position_v2':
            diagonal=torch.linalg.vector_norm(self.mapper.size_xyz)
            center=self.mapper.origin_xyz+self.mapper.size_xyz*.5
            position_xy=((state[...,:2]-center[:2])/(self.mapper.size_xyz[:2]*.5)).clamp(-1.1,1.1)
            critic_agent=torch.cat((ego,task,(nearest/diagonal).clamp(0.,1.),position_xy),dim=-1)
        else:
            critic_agent=torch.cat((ego,task,nearest),dim=-1)
        if critic_agent.shape[-1]>self.critic_agent_state_dim:
            raise ValueError('critic agent width would truncate observation features')
        critic_agent = F.pad(critic_agent, (0, self.critic_agent_state_dim - critic_agent.shape[-1]))
        map_channels = torch.stack(
            ((self.mapper.state == UNKNOWN).float(), (self.mapper.state == FREE).float(),
             (self.mapper.state == OCCUPIED).float(), frontier.float()),
            dim=1,
        )
        global_map = F.adaptive_avg_pool3d(map_channels, (8, 16, 16))
        critic = {"agent_state": critic_agent, "global_map": global_map}
        visibility = unknown_fraction
        if self.lidar_visibility is not None:
            worlds = torch.arange(self.worlds,device=self.device)[:,None].expand(self.worlds,self.agents).reshape(-1)
            visibility = self.lidar_visibility.fraction(state[...,:3].reshape(-1,3),
                state[...,3:7].reshape(-1,4),worlds).reshape(self.worlds,self.agents)
            if self.agent_alive is not None:
                visibility = visibility*self.agent_alive
        potential = ExplorationPotentialState(
            region_distance_m=distance,
            assigned_coverage=active_coverage,
            visible_unknown_fraction=visibility,
            reference_yaw_error_rad=yaw_error,
            reference_height_error_m=height_error,
            translation_yaw_error_rad=translation_yaw_error,
            reference_forward_gate=forward_gate,
        )
        metrics = {
            'visibility_score':visibility,
            "coverage": coverage,
            "home_coverage": home_coverage,
            "active_coverage": active_coverage,
            "reference_points_xy": references,
            "nearest_peer_center_distance_m": (peer_distance + torch.eye(self.agents, device=self.device)[None] * 1.0e6).amin(-1),
            "predicted_nearest_peer_center_distance_m": (
                predicted_peer_distance + torch.eye(self.agents, device=self.device)[None] * 1.0e6
            ).amin(-1),
        }
        return observation, critic, potential, metrics

