"""2026-10-16: shared mapping flight model; preserve task limits and timing.

SU17 dynamics and velocity_pid_v2 come from Gitee 4fa3fcdc. Velocity actions
use the velocity loop directly. Position/trajectory callers retain an explicit
outer position correction, followed by the same velocity PID and mixer.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
import yaml

from .su17.px4_velocity_controller import PX4VelocityController
from .su17.velocity_pid import VelocityPIDConfig, VelocityPIDController


PARAMETERS = Path(__file__).with_name("su17") / "parameters.yaml"
SOURCE_COMMIT = "4fa3fcdc7c361fa9026ae2dca370beed865d8151"


def yaw_control_config(cfg):
    config = deepcopy(cfg["drone"].get("yaw_control", {"version": "heading_only_v1"}))
    version = config.get("version")
    if version not in ("heading_only_v1", "rate_feedforward_v1"):
        raise ValueError(f"unknown yaw controller version: {version}")
    if version == "rate_feedforward_v1":
        for key in ("attitude_gain", "angular_rate_gain", "heading_error_limit_deg"):
            if not math.isfinite(float(config[key])) or float(config[key]) <= 0:
                raise ValueError(f"yaw_control.{key} must be finite and positive")
        if float(config["heading_error_limit_deg"]) >= 180:
            raise ValueError("yaw heading error limit must be smaller than 180 degrees")
    return config


def advance_yaw_reference(reference, rate, heading, dt, error_limit=None):
    """Integrate world-Z rate, optionally bounding wrapped heading error."""
    result = reference + rate * float(dt)
    if error_limit is not None:
        error = torch.atan2(torch.sin(result - heading), torch.cos(result - heading))
        result = heading + error.clamp(-float(error_limit), float(error_limit))
    return torch.atan2(torch.sin(result), torch.cos(result))


def flight_model_contract(cfg):
    """Serializable identity for reports and checkpoint compatibility."""
    drone = cfg["drone"]
    contract = {
        "model": str(drone["model"]),
        "controller": deepcopy(drone.get("controller", {"version": "lee_position_v1"})),
        "source_commit": SOURCE_COMMIT if str(drone["model"]).lower() == "su17" else None,
    }
    if str(drone["model"]).lower() == "su17":
        contract["yaw_control"] = yaw_control_config(cfg)
        # Local adaptations are part of the flight model, beyond the upstream commit.
        base = Path(__file__).parent
        names = ("flight_model.py", "su17/parameters.yaml", "su17/isaac_model.py",
                 "su17/rotor_group.py", "su17/velocity_pid.py", "su17/tensor_math.py",
                 "su17/px4_velocity_controller.py", "su17/px4_velocity_controller_su17.yaml")
        contract["implementation_sha256"] = {
            name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in names
        }
    return contract


def create_drone(cfg):
    # 2026-10-16: Isaac imports stay inside construction, after SimulationApp.
    if str(cfg["drone"]["model"]).lower() == "su17":
        from .su17.isaac_model import SU17Mapping
        cls = SU17Mapping
    else:
        from omni_drones.robots.drone import MultirotorBase
        cls = MultirotorBase.REGISTRY[cfg["drone"]["model"]]
    return cls(cfg=cls.cfg_cls(force_sensor=False))


def local_collision_size(drone, dimensions):
    """Author a metre-sized collision envelope under the scaled SU17 asset."""
    scale = float(getattr(drone, "geometry_scale", 1.0))
    return [float(value) / scale for value in dimensions]


def _limit_norm(value, maximum):
    return value * (float(maximum) / value.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1)


class MappingFlightController(nn.Module):
    """Shape/reset adapter; one PID state per world and drone, all controlled."""

    def __init__(self, cfg, params, shape):
        super().__init__()
        self.shape = tuple(int(value) for value in shape)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("flight controller requires [world, drone] shape")
        self.dt = float(cfg["sim"]["physics_dt"])
        self.speed = float(cfg["control"]["max_speed_mps"])
        self.slew = float(cfg["control"]["max_acceleration_mps2"])
        self.velocity_control = str(cfg["drone"]["model"]).lower() == "su17"
        self.yaw_config = yaw_control_config(cfg) if self.velocity_control else {"version": "heading_only_v1"}
        self.yaw_rate_feedforward = self.yaw_config["version"] == "rate_feedforward_v1"
        self.heading_error_limit = (math.radians(float(self.yaw_config["heading_error_limit_deg"]))
                                    if self.yaw_rate_feedforward else None)
        config = dict(cfg["drone"].get("controller", {}))
        self.position_gain = float(config.pop("position_gain", 1.0))
        if self.velocity_control:
            if config.get("version") != "velocity_pid_v2":
                raise ValueError("SU17 mapping requires explicit velocity_pid_v2 configuration")
            # 1v1 selects pursuer 0. Mapping must control every drone in a world.
            config["controlled_drone_indices"] = tuple(range(self.shape[1]))
            inner = PX4VelocityController(g=9.81, uav_params=params)
            if self.yaw_rate_feedforward:
                inertia_z = float(params["inertia"]["zz"])
                inner.attitude_gain[2] = float(self.yaw_config["attitude_gain"]) / inertia_z
                inner.angular_rate_gain[2] = float(self.yaw_config["angular_rate_gain"]) / inertia_z
            self.inner = VelocityPIDController(inner, dt=self.dt, config=VelocityPIDConfig.from_mapping(config))
        else:
            from omni_drones.controllers import LeePositionController
            self.inner = LeePositionController(g=9.81, uav_params=params)
        self.register_buffer("previous_setpoint", torch.zeros(*self.shape, 3), persistent=False)

    def reset(self, env_ids=None):
        index = slice(None) if env_ids is None else env_ids
        self.previous_setpoint[index] = 0
        if self.velocity_control:
            self.inner.reset(env_ids)

    @torch.no_grad()
    def advance_yaw_reference(self, reference, rate, heading):
        return advance_yaw_reference(reference, rate, heading, self.dt, self.heading_error_limit)

    @torch.no_grad()
    def forward(self, root_state, target_pos=None, target_vel=None, target_acc=None,
                target_yaw=None, body_rate=False, target_yaw_rate=None):
        if not self.velocity_control:
            return self.inner(root_state, target_pos=target_pos, target_vel=target_vel,
                              target_acc=target_acc, target_yaw=target_yaw, body_rate=body_rate)
        output_shape = root_state.shape[:-1]
        state = root_state.reshape(*self.shape, 13)

        def vector(value):
            if value is None:
                return torch.zeros_like(state[..., :3])
            return torch.as_tensor(value, device=state.device, dtype=state.dtype).expand(*output_shape, 3).reshape(*self.shape, 3)

        velocity = vector(target_vel)
        if target_pos is not None:
            # 2026-10-16: only the trajectory/hover entry uses position feedback.
            # Velocity-policy calls omit target_pos and remain identical to 1v1.
            velocity = _limit_norm(velocity + self.position_gain * (vector(target_pos) - state[..., :3]), self.speed)
            velocity = self.previous_setpoint + _limit_norm(velocity - self.previous_setpoint, self.slew * self.dt)
            acceleration = (velocity - self.previous_setpoint) / self.dt
        else:
            acceleration = ((velocity - self.previous_setpoint) / self.dt
                            if target_acc is None else vector(target_acc))
        self.previous_setpoint.copy_(velocity)
        yaw = None
        if target_yaw is not None:
            yaw = torch.as_tensor(target_yaw, device=state.device, dtype=state.dtype)
            if yaw.numel() == 1:
                yaw = yaw.expand(*self.shape, 1)
            else:
                yaw = yaw.reshape(*self.shape, 1)
        yaw_rate = None
        if self.yaw_rate_feedforward and target_yaw_rate is not None:
            yaw_rate = torch.as_tensor(target_yaw_rate, device=state.device, dtype=state.dtype)
            yaw_rate = yaw_rate.expand(*self.shape, 1) if yaw_rate.numel() == 1 else yaw_rate.reshape(*self.shape, 1)
        result = self.inner.compute(state, target_vel=velocity, target_acc=acceleration,
                                    target_yaw=yaw, body_rate=body_rate, target_yaw_rate=yaw_rate)
        return result.reshape(*output_shape, result.shape[-1])


def create_controller(cfg, drone):
    return MappingFlightController(cfg, drone.params, drone.shape).to(drone.device)
