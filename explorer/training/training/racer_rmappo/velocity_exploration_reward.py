"""Measured and potential-based rewards for velocity exploration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor
from .coverage_completion import coverage_milestone_settings
from .coverage_information_gain import coverage_information_gain_settings, late_information_gain_bonus


@dataclass(frozen=True)
class ExplorationPotentialState:
    region_distance_m: Tensor
    assigned_coverage: Tensor
    visible_unknown_fraction: Tensor
    reference_yaw_error_rad: Tensor
    reference_height_error_m: Tensor | None = None
    translation_yaw_error_rad: Tensor | None = None
    reference_forward_gate: Tensor | None = None


class ExplorationPotential:
    """RACER-inspired rule guidance without executing the rule action."""

    def __init__(self, config: Mapping[str, float], gamma_per_second: float) -> None:
        self.distance_scale = float(config["distance_scale_m"])
        self.distance_weight = float(config["distance_weight"])
        self.coverage_weight = float(config["coverage_weight"])
        self.visibility_weight = float(config["visibility_weight"])
        self.yaw_weight = float(config["reference_yaw_weight"])
        self.height_weight = float(config.get('reference_height_weight', 0.))
        self.reward_weight = float(config["reward_weight"])
        self.gamma = float(gamma_per_second)
        values = (
            self.distance_scale,
            self.distance_weight,
            self.coverage_weight,
            self.visibility_weight,
            self.yaw_weight,
            self.height_weight,
            self.reward_weight,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values) or self.distance_scale <= 0:
            raise ValueError("invalid exploration potential settings")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma_per_second must be in (0, 1]")

    def value(self, state: ExplorationPotentialState) -> Tensor:
        distance = 1.0 - (state.region_distance_m / self.distance_scale).clamp(0.0, 1.0)
        coverage = state.assigned_coverage.clamp(0.0, 1.0)
        visibility = state.visible_unknown_fraction.clamp(0.0, 1.0)
        yaw = 0.5 * (torch.cos(state.reference_yaw_error_rad) + 1.0)
        height = (torch.zeros_like(distance) if state.reference_height_error_m is None else
                  torch.exp(-state.reference_height_error_m.abs()))
        return (
            self.distance_weight * distance
            + self.coverage_weight * coverage
            + self.visibility_weight * visibility
            + self.yaw_weight * yaw
            + self.height_weight * height
        )

    def transition(
        self,
        before: ExplorationPotentialState,
        after: ExplorationPotentialState,
        elapsed_seconds: float,
        terminated: Tensor,
    ) -> Tensor:
        if not math.isfinite(float(elapsed_seconds)) or elapsed_seconds <= 0.0:
            raise ValueError("elapsed_seconds must be positive and finite")
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=before.region_distance_m.device)
        successor = torch.where(terminated, torch.zeros_like(self.value(after)), self.value(after))
        return self.reward_weight * (self.gamma ** float(elapsed_seconds) * successor - self.value(before))


def exterior_clearance_from_centers(center_distance_m: Tensor, dimensions_m: tuple[float, float, float]) -> Tensor:
    """Conservative hull gap using each vehicle's horizontal enclosing radius."""
    if len(dimensions_m) != 3 or any(value <= 0.0 for value in dimensions_m):
        raise ValueError("invalid vehicle dimensions")
    horizontal_radius = 0.5 * math.hypot(float(dimensions_m[0]), float(dimensions_m[1]))
    return center_distance_m - 2.0 * horizontal_radius


def boundary_outward_cost(positions, commands_world, lower, upper, speed_limits, margin_m=2.):
    """Penalize outward command components near known flight limits only.

    Inward/tangential travel and an in-place yaw change have zero cost. This is
    a learning signal; the physical controller still owns the hard limit.
    """
    positive=((margin_m-(upper-positions))/margin_m).clamp(0.,1.)
    negative=((margin_m-(positions-lower))/margin_m).clamp(0.,1.)
    scaled=commands_world/speed_limits
    return (positive*scaled.clamp_min(0.).square()+negative*scaled.clamp_max(0.).square()).sum(-1).clamp(max=1.)


def soft_clearance_penalty(clearance_m: Tensor, safe_clearance_m: float) -> Tensor:
    if not math.isfinite(float(safe_clearance_m)) or safe_clearance_m <= 0.0:
        raise ValueError("safe clearance must be positive and finite")
    return (1.0 - clearance_m / float(safe_clearance_m)).clamp(0.0, 1.0).square()


def rvo_predicted_peer_clearance(
    positions_xyz_m: Tensor,
    current_velocity_xyz_mps: Tensor,
    commanded_velocity_xy_mps: Tensor,
    vehicle_dimensions_m: tuple[float, float, float],
    *,
    horizon_s: float,
    command_delay_s: float = 0.5,
    agent_alive: Tensor | None = None,
) -> Tensor:
    """Return each agent's minimum predicted hull clearance to another agent.

    This is an RVO-inspired velocity-obstacle signal, not an RVO controller:
    the policy still owns the velocity command.  The short initial segment
    follows measured velocity to account for momentum, then the predictor uses
    the candidate world-frame command.  Closest approach is solved in closed
    form for both segments, so cost scales with agent pairs rather than the
    prediction horizon's sample count.
    """
    position = torch.as_tensor(positions_xyz_m)
    current_velocity = torch.as_tensor(
        current_velocity_xyz_mps, dtype=position.dtype, device=position.device
    )
    command_velocity = torch.as_tensor(
        commanded_velocity_xy_mps, dtype=position.dtype, device=position.device
    )
    if position.ndim != 3 or position.shape[-1] < 2:
        raise ValueError("positions must have shape [world,agent,xyz]")
    if current_velocity.shape != position.shape or command_velocity.shape != (*position.shape[:2], 2):
        raise ValueError("peer predictor state/action shapes are inconsistent")
    if position.shape[1] < 2:
        return position.new_full(position.shape[:2], float("inf"))
    if not math.isfinite(float(horizon_s)) or horizon_s <= 0.0:
        raise ValueError("horizon_s must be positive and finite")
    if not math.isfinite(float(command_delay_s)) or command_delay_s < 0.0:
        raise ValueError("command_delay_s must be nonnegative and finite")
    if len(vehicle_dimensions_m) != 3 or any(float(v) <= 0.0 for v in vehicle_dimensions_m):
        raise ValueError("invalid vehicle dimensions")

    relative_position = position[:, None, :, :2] - position[:, :, None, :2]
    current_relative_velocity = (
        current_velocity[:, None, :, :2] - current_velocity[:, :, None, :2]
    )
    command_relative_velocity = (
        command_velocity[:, None, :, :] - command_velocity[:, :, None, :]
    )
    delay = min(float(command_delay_s), float(horizon_s))

    current_speed_sq = current_relative_velocity.square().sum(dim=-1)
    time_current = (
        -(relative_position * current_relative_velocity).sum(dim=-1)
        / current_speed_sq.clamp_min(1.0e-8)
    ).clamp(0.0, delay)
    distance_current = torch.linalg.vector_norm(
        relative_position + time_current[..., None] * current_relative_velocity, dim=-1
    )

    position_after_delay = relative_position + delay * current_relative_velocity
    remaining = max(float(horizon_s) - delay, 0.0)
    command_speed_sq = command_relative_velocity.square().sum(dim=-1)
    time_command = (
        -(position_after_delay * command_relative_velocity).sum(dim=-1)
        / command_speed_sq.clamp_min(1.0e-8)
    ).clamp(0.0, remaining)
    distance_command = torch.linalg.vector_norm(
        position_after_delay + time_command[..., None] * command_relative_velocity, dim=-1
    )
    predicted_center_distance = torch.minimum(distance_current, distance_command)
    diagonal = torch.eye(position.shape[1], dtype=torch.bool, device=position.device)[None]
    predicted_center_distance = predicted_center_distance.masked_fill(diagonal, float("inf"))
    if agent_alive is not None:
        alive = torch.as_tensor(agent_alive, dtype=torch.bool, device=position.device)
        if alive.shape != position.shape[:2]:
            raise ValueError('agent_alive must have shape [world,agent]')
        predicted_center_distance = predicted_center_distance.masked_fill(
            ~(alive[:, :, None] & alive[:, None, :]), float('inf'))
    nearest_center_distance = predicted_center_distance.amin(dim=-1)
    if agent_alive is not None:
        nearest_center_distance = torch.nan_to_num(nearest_center_distance, posinf=1.e6)
    horizontal_radius = 0.5 * math.hypot(
        float(vehicle_dimensions_m[0]), float(vehicle_dimensions_m[1])
    )
    return nearest_center_distance - 2.0 * horizontal_radius


class VelocityExplorationReward:
    """Compose only quantities observable or measured during execution."""

    def __init__(self, config: Mapping[str, object], gamma_per_second: float) -> None:
        self.cfg = config
        self.potential = ExplorationPotential(config["potential"], gamma_per_second)
        self.coverage_milestone_specs = coverage_milestone_settings(config)
        self.coverage_gain_settings = coverage_information_gain_settings(config)

    def transition(
        self,
        *,
        assigned_new_voxels: Tensor,
        team_unique_new_voxels: Tensor,
        obstacle_clearance_m: Tensor,
        nearest_peer_center_distance_m: Tensor,
        action: Tensor,
        previous_action: Tensor,
        potential_before: ExplorationPotentialState,
        potential_after: ExplorationPotentialState,
        elapsed_seconds: float,
        collision: Tensor,
        out_of_bounds: Tensor,
        terminated: Tensor,
        home_region_just_completed: Tensor | None = None,
        team_completed: Tensor | None = None,
        team_target_first_reached: Tensor | None = None,
        team_completion_quality: Tensor | None = None,
        team_coverage_milestones_first_reached: Tensor | None = None,
        predicted_nearest_peer_center_distance_m: Tensor | None = None,
        predicted_obstacle_clearance_m: Tensor | None = None,
        rvo_predicted_peer_clearance_m: Tensor | None = None,
        action_conditioned_obstacle_clearance_m: Tensor | None = None,
        assigned_new_area_m2: Tensor | None = None,
        team_unique_new_area_m2: Tensor | None = None,
        assigned_new_free_volume_m3: Tensor | None = None,
        team_unique_new_free_volume_m3: Tensor | None = None,
        team_coverage_before: Tensor | None = None,
        boundary_command_cost: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if action.shape != previous_action.shape or action.shape[-1] != 4:
            raise ValueError("actions must have equal [...,4] shapes")
        information = (
            assigned_new_voxels * float(self.cfg["assigned_new_voxel"])
            + team_unique_new_voxels * float(self.cfg["team_unique_new_voxel"])
        )
        if float(self.cfg.get('assigned_new_free_volume_m3', 0.)) or float(self.cfg.get('team_unique_new_free_volume_m3', 0.)):
            if assigned_new_free_volume_m3 is None or team_unique_new_free_volume_m3 is None:
                raise ValueError('volume reward requires first-observed FREE voxel volume')
            information = information + assigned_new_free_volume_m3 * float(self.cfg.get('assigned_new_free_volume_m3', 0.))
            information = information + team_unique_new_free_volume_m3 * float(self.cfg.get('team_unique_new_free_volume_m3', 0.))
        if float(self.cfg.get('assigned_new_area_m2', 0.)) or float(self.cfg.get('team_unique_new_area_m2', 0.)):
            if assigned_new_area_m2 is None or team_unique_new_area_m2 is None:
                raise ValueError('area reward requires first-observed horizontal-area counts')
            information = information + assigned_new_area_m2 * float(self.cfg.get('assigned_new_area_m2', 0.))
            information = information + team_unique_new_area_m2 * float(self.cfg.get('team_unique_new_area_m2', 0.))
        late_information = None
        if self.coverage_gain_settings is not None:
            if team_coverage_before is None:
                raise ValueError('information gain coverage ramp requires pre-observation team coverage')
            late_information = late_information_gain_bonus(
                information, team_coverage_before, self.coverage_gain_settings,
                float(self.cfg['information_gain_cap']), ~(collision | out_of_bounds).any(-1))
        information = information.clamp(max=float(self.cfg["information_gain_cap"]))
        obstacle = -float(self.cfg["near_obstacle_weight"]) * soft_clearance_penalty(
            obstacle_clearance_m, float(self.cfg["obstacle_surface_clearance_m"])
        )
        if predicted_obstacle_clearance_m is None:
            predicted_obstacle_clearance_m = obstacle_clearance_m
        predictive_obstacle = -float(self.cfg.get("predictive_obstacle_weight", 0.0)) * soft_clearance_penalty(
            predicted_obstacle_clearance_m, float(self.cfg["obstacle_surface_clearance_m"])
        )
        if action_conditioned_obstacle_clearance_m is None:
            action_conditioned_obstacle_clearance_m = predicted_obstacle_clearance_m
        action_conditioned_obstacle = -float(
            self.cfg.get("action_conditioned_obstacle_weight", 0.0)
        ) * soft_clearance_penalty(
            action_conditioned_obstacle_clearance_m,
            float(self.cfg.get(
                "action_conditioned_obstacle_safe_m",
                self.cfg["obstacle_surface_clearance_m"],
            )),
        )
        peer_gap = exterior_clearance_from_centers(
            nearest_peer_center_distance_m, tuple(float(v) for v in self.cfg["vehicle_dimensions_m"])
        )
        peer = -float(self.cfg["near_peer_weight"]) * soft_clearance_penalty(
            peer_gap, float(self.cfg["inter_drone_surface_clearance_m"])
        )
        if predicted_nearest_peer_center_distance_m is None:
            predicted_nearest_peer_center_distance_m = nearest_peer_center_distance_m
        predicted_peer_gap = exterior_clearance_from_centers(
            predicted_nearest_peer_center_distance_m,
            tuple(float(v) for v in self.cfg["vehicle_dimensions_m"]),
        )
        predictive_peer = -float(self.cfg.get("predictive_peer_weight", 0.0)) * soft_clearance_penalty(
            predicted_peer_gap, float(self.cfg["inter_drone_surface_clearance_m"])
        )
        if rvo_predicted_peer_clearance_m is None:
            rvo_predicted_peer_clearance_m = predicted_peer_gap
        rvo_peer = -float(self.cfg.get("rvo_peer_weight", 0.0)) * soft_clearance_penalty(
            rvo_predicted_peer_clearance_m,
            float(self.cfg["inter_drone_surface_clearance_m"]),
        )
        smooth = -float(self.cfg["action_delta_weight"]) * (action - previous_action).square().sum(-1)
        vertical = -float(self.cfg["vertical_action_weight"]) * action[..., 2].square()
        forward = action[..., 0].clamp_min(0.0)
        lateral_outside_view = (
            action[..., 1].abs()
            - float(self.cfg["forward_view_lateral_ratio"]) * forward
        ).clamp_min(0.0)
        blind_motion = -float(self.cfg["blind_motion_weight"]) * (
            action[..., 0].clamp_max(0.0).square() + lateral_outside_view.square()
        )
        # The region scheduler supplies only a reference direction, never a
        # trajectory.  Turning the current yaw error into a weak action-space
        # target gives PPO an immediate learning signal before delayed map
        # coverage is available.  A policy may still depart from this target
        # whenever the measured safety/information terms make that worthwhile.
        yaw_rate_limit = float(self.cfg.get("max_yaw_rate_rps", 1.0))
        yaw_time_constant = float(self.cfg["reference_yaw_time_constant_s"])
        if not math.isfinite(yaw_time_constant) or yaw_time_constant <= 0.0:
            raise ValueError("reference_yaw_time_constant_s must be positive and finite")
        if not math.isfinite(yaw_rate_limit) or yaw_rate_limit <= 0.0:
            raise ValueError("max_yaw_rate_rps must be positive and finite")
        desired_yaw_action = (
            potential_before.reference_yaw_error_rad / (yaw_time_constant * yaw_rate_limit)
        ).clamp(-1.0, 1.0)
        reference_yaw_style = -float(self.cfg["reference_yaw_action_weight"]) * (
            action[..., 3] - desired_yaw_action
        ).square()
        cruise_fraction = float(self.cfg["reference_forward_cruise_fraction"])
        if not math.isfinite(cruise_fraction) or not 0.0 <= cruise_fraction <= 1.0:
            raise ValueError("reference_forward_cruise_fraction must be in [0, 1]")
        translation_yaw = (potential_before.reference_yaw_error_rad if potential_before.translation_yaw_error_rad is None
                           else potential_before.translation_yaw_error_rad)
        yaw_alignment = torch.cos(translation_yaw).clamp(0.0, 1.0)
        distance_gate = (potential_before.region_distance_m.clamp(0.0, 1.0) if potential_before.reference_forward_gate is None
                         else potential_before.reference_forward_gate)
        desired_forward_action = cruise_fraction * yaw_alignment * distance_gate
        reference_forward_style = -float(self.cfg["reference_forward_action_weight"]) * (
            action[..., 0] - desired_forward_action
        ).square()
        potential = self.potential.transition(
            potential_before, potential_after, elapsed_seconds, terminated
        )
        terminal = (
            collision.to(action.dtype) * float(self.cfg["collision_terminal"])
            + out_of_bounds.to(action.dtype) * float(self.cfg["out_of_bounds_terminal"])
        )
        step = torch.full_like(information, float(self.cfg["step"]))
        if home_region_just_completed is None:
            home_region_just_completed = torch.zeros_like(collision)
        if team_completed is None:
            team_completed = torch.zeros_like(collision)
        completion = (
            torch.as_tensor(home_region_just_completed, device=action.device, dtype=action.dtype)
            * float(self.cfg.get("first_home_region_complete", 0.0))
            + torch.as_tensor(team_completed, device=action.device, dtype=action.dtype)
            * float(self.cfg.get("team_complete", 0.0))
        )
        healthy = ~(collision | out_of_bounds)
        # Bonuses are events, never a per-step payment for staying above a threshold.
        milestone = torch.zeros_like(information)
        quality = torch.zeros_like(information)
        if team_target_first_reached is not None:
            milestone = (team_target_first_reached & healthy).to(action.dtype) * float(
                self.cfg.get("team_target_first_reached", 0.0))
        if team_completion_quality is not None:
            quality = (team_completion_quality.clamp(0., 1.) * team_completed * healthy
                       * float(self.cfg.get("team_completion_quality", 0.0)))
        completion = completion * healthy
        components = {
            "information_gain": information,
            "rule_potential": potential,
            "near_obstacle": obstacle,
            "predictive_obstacle": predictive_obstacle,
            "action_conditioned_obstacle": action_conditioned_obstacle,
            "near_peer": peer,
            "predictive_peer": predictive_peer,
            "rvo_peer": rvo_peer,
            "action_smoothness": smooth,
            "vertical_action": vertical,
            "blind_motion": blind_motion,
            "reference_yaw_style": reference_yaw_style,
            "reference_forward_style": reference_forward_style,
            "terminal": terminal,
            "target_milestone": milestone,
            "completion_quality": quality,
            "step": step,
            "completion": completion,
        }
        if float(self.cfg.get('boundary_outward_weight',0.)):
            if boundary_command_cost is None:
                raise ValueError('boundary-aware reward requires the measured command/boundary cost')
            components['boundary_outward']=-float(self.cfg['boundary_outward_weight'])*boundary_command_cost
        if late_information is not None:
            components['late_information_gain'] = late_information
        if self.coverage_milestone_specs:
            events = team_coverage_milestones_first_reached
            if events is None or events.shape != (*information.shape, len(self.coverage_milestone_specs)):
                raise ValueError('coverage milestones require per-agent first-crossing events')
            for index, (threshold, bonus) in enumerate(self.coverage_milestone_specs):
                components[f'coverage_milestone_{100*threshold:g}'] = (
                    events[..., index].bool() & healthy).to(action.dtype) * bonus
        scale = float(self.cfg.get("total_scale", 1.0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("reward total_scale must be positive and finite")
        return scale * sum(components.values()), components

