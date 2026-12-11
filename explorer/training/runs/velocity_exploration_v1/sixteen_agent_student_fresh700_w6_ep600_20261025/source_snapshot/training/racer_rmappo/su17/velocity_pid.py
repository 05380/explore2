"""1v1 本地速度 PID；复用原姿态/角速度/混控，不改共享飞控与物理参数。"""
from __future__ import annotations

from dataclasses import dataclass, fields
import copy
import math
from typing import Mapping

import torch
from torch import nn


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} 必须{'大于' if positive else '不小于'} 0")
    return float(value)


@dataclass(frozen=True)
class VelocityPIDConfig:
    """候选仿真增益，未声称与具体真机等价；I 状态/上限的单位为 m/s²。"""
    version: str = "velocity_pid_v1"
    kp: tuple[float, float, float] = (2.4, 2.4, 3.0)
    ki: tuple[float, float, float] = (0.8, 0.8, 1.0)
    kd: tuple[float, float, float] = (0.15, 0.15, 0.05)
    integral_limit: tuple[float, float, float] = (5.0, 5.0, 3.0)
    derivative_cutoff_hz: float = 5.0
    antiwindup_gain: float = 2.0
    controlled_drone_indices: tuple[int, ...] = (0,)
    acceleration_limit_xy: float | None = None  # None 保留旧 inner 的水平上限
    feedforward_cutoff_hz: float | None = None  # v2 显式启用；v1 保留原前馈直通

    def __post_init__(self):
        if self.version not in ("velocity_pid_v1", "velocity_pid_v2"):
            raise ValueError("velocity controller version 必须为 velocity_pid_v1 或 velocity_pid_v2")
        if self.version == "velocity_pid_v1":
            if self.feedforward_cutoff_hz is not None:
                raise ValueError("velocity_pid_v1 不支持前馈滤波，请显式迁移到 velocity_pid_v2")
        else:
            object.__setattr__(self, "feedforward_cutoff_hz",
                               _number(self.feedforward_cutoff_hz, "feedforward_cutoff_hz", positive=True))
        for name in ("kp", "ki", "kd", "integral_limit"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ValueError(f"{name} 必须为三个数")
            object.__setattr__(self, name, tuple(_number(v, name) for v in values))
        for name in ("derivative_cutoff_hz", "antiwindup_gain"):
            object.__setattr__(self, name, _number(getattr(self, name), name, positive=name == "derivative_cutoff_hz"))
        if self.acceleration_limit_xy is not None:
            object.__setattr__(self, "acceleration_limit_xy",
                               _number(self.acceleration_limit_xy, "acceleration_limit_xy", positive=True))
        indices = self.controlled_drone_indices
        if (not isinstance(indices, (list, tuple)) or not indices
                or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("controlled_drone_indices 必须为互异的非负整数")
        object.__setattr__(self, "controlled_drone_indices", tuple(indices))

    @classmethod
    def from_mapping(cls, values: Mapping | None = None):
        values = dict(values or {})
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"未知速度 PID 配置：{sorted(unknown)}")
        # OmegaConf 的 ListConfig 通过 list() 归一化，不要求此模块依赖 OmegaConf。
        for name in ("kp", "ki", "kd", "integral_limit", "controlled_drone_indices"):
            if name in values and not isinstance(values[name], (str, bytes)):
                try:
                    values[name] = tuple(values[name])
                except TypeError:
                    pass
        return cls(**values)


class VelocityPID(nn.Module):
    """纯 torch 外环，状态形状 [env, drone, 3]，显式使用物理子步 dt。

    compute 先输出本步加速度，update_integral 再结合本步电机饱和更新下一步 I；
    两者必须配对。D 取测量速度的差分低通，避免速度设定阶跃的 D kick。
    """
    def __init__(self, config: VelocityPIDConfig, *, dt: float, gravity_magnitude: float,
                 acceleration_limit_xy: float, acceleration_limit_up: float,
                 acceleration_limit_down: float, max_tilt_rad: float):
        super().__init__()
        self.config = config
        self.dt = _number(dt, "physics dt", positive=True)
        self.gravity_magnitude = _number(gravity_magnitude, "gravity_magnitude", positive=True)
        for name, value in (("acceleration_limit_xy", acceleration_limit_xy),
                            ("acceleration_limit_up", acceleration_limit_up),
                            ("acceleration_limit_down", acceleration_limit_down)):
            setattr(self, name, _number(value, name, positive=True))
        self.max_tilt_rad = _number(max_tilt_rad, "max_tilt_rad", positive=True)
        if self.max_tilt_rad >= math.pi / 2:
            raise ValueError("max_tilt_rad 必须小于 pi/2")
        self.derivative_alpha = -math.expm1(-2 * math.pi * config.derivative_cutoff_hz * self.dt)
        self.feedforward_alpha = (None if config.feedforward_cutoff_hz is None else
                                  -math.expm1(-2 * math.pi * config.feedforward_cutoff_hz * self.dt))
        for name in ("kp", "ki", "kd", "integral_limit"):
            self.register_buffer(name, torch.tensor(getattr(config, name)), persistent=False)
        # 控制器状态属于当前仿真回合，不作为策略 checkpoint 的学习参数保存。
        for name in ("integral", "previous_velocity", "filtered_acceleration", "filtered_feedforward",
                     "integral_removal"):
            self.register_buffer(name, torch.empty(0), persistent=False)
        self.register_buffer("initialized", torch.empty(0, dtype=torch.bool), persistent=False)
        self._pending = None
        self._feedback_excess = None

    def _ensure_state(self, velocity):
        if velocity.ndim != 3 or velocity.shape[-1] != 3 or not velocity.is_floating_point():
            raise ValueError("velocity 必须为浮点 [env, drone, 3]")
        if self.integral.numel() == 0:
            for name in ("kp", "ki", "kd", "integral_limit"):
                setattr(self, name, getattr(self, name).to(velocity))
            self.integral = torch.zeros_like(velocity)
            self.previous_velocity = torch.zeros_like(velocity)
            self.filtered_acceleration = torch.zeros_like(velocity)
            self.filtered_feedforward = torch.zeros_like(velocity)
            self.integral_removal = torch.zeros_like(velocity)
            self.initialized = torch.zeros_like(velocity[..., :1], dtype=torch.bool)
        elif (self.integral.shape != velocity.shape or self.integral.device != velocity.device
              or self.integral.dtype != velocity.dtype):
            raise ValueError("PID 批形状/device/dtype 已固定；切换设备请显式 .to()，新批形状请新建控制器")

    @torch.no_grad()
    def reset(self, env_ids=None):
        if self.integral.numel() == 0:
            return
        index = slice(None) if env_ids is None else env_ids
        for name in ("integral", "previous_velocity", "filtered_acceleration", "filtered_feedforward",
                     "integral_removal", "initialized"):
            getattr(self, name)[index] = 0
        self._pending = None
        self._feedback_excess = None

    def limit_acceleration(self, acceleration, *, acceleration_limit_xy=None):
        """与原 PX4VelocityController 一致的竖直、水平、倾角限制。"""
        limited = acceleration.clone()
        limited[..., 2].clamp_(-self.acceleration_limit_down, self.acceleration_limit_up)
        vertical = (self.gravity_magnitude + limited[..., 2:3]).clamp_min(1e-3)
        xy_limit = self.acceleration_limit_xy if acceleration_limit_xy is None else acceleration_limit_xy
        horizontal_limit = (vertical * math.tan(self.max_tilt_rad)).clamp_max(xy_limit)
        norm = torch.linalg.vector_norm(limited[..., :2], dim=-1, keepdim=True).clamp_min(1e-6)
        limited[..., :2] *= (horizontal_limit / norm).clamp_max(1)
        return limited

    @torch.no_grad()
    def compute(self, velocity, target_velocity, target_acc=None):
        if self._pending is not None:
            raise RuntimeError("上一子步缺少 update_integral")
        self._ensure_state(velocity)
        error = target_velocity.expand_as(velocity) - velocity
        feedforward = torch.zeros_like(velocity) if target_acc is None else target_acc.expand_as(velocity)
        if self.feedforward_alpha is not None:
            # 只平滑加速度前馈。速度误差仍即时反馈，不改变策略动作或速度设定点斜坡。
            self.filtered_feedforward.lerp_(feedforward, self.feedforward_alpha)
            feedforward = self.filtered_feedforward
        measured_acceleration = (velocity - self.previous_velocity) / self.dt
        filtered = self.filtered_acceleration + self.derivative_alpha * (measured_acceleration - self.filtered_acceleration)
        self.filtered_acceleration.copy_(torch.where(self.initialized, filtered, 0.0))
        self.previous_velocity.copy_(velocity)
        self.initialized.fill_(True)
        feedback = self.kp * error + self.integral - self.kd * self.filtered_acceleration
        requested = feedback + feedforward
        limited = self.limit_acceleration(requested)
        self._pending = (error, requested - limited)
        if self.config.version == "velocity_pid_v2":
            self._feedback_excess = feedback - self.limit_acceleration(feedback)
        return limited

    @torch.no_grad()
    def update_integral(self, *, rotor_saturated=None, active_mask=None):
        if self._pending is None:
            raise RuntimeError("update_integral 必须在 compute 之后调用一次")
        error, excess = self._pending
        self._pending = None
        delta = self.ki * error * self.dt
        # 超出加速度/倾角可行域时，仅阻止把输出继续向饱和方向推的积分。
        delta = torch.where(delta * excess > 0, 0.0, delta)
        if rotor_saturated is None:
            rotor_saturated = torch.zeros_like(error[..., :1], dtype=torch.bool)
        rotor_saturated = rotor_saturated.expand_as(error)
        # 原混控只公开裁剪后的电机指令：触边时保守冻结增大 |I| 的方向，允许退回零。
        unwind_delta = torch.where(delta * self.integral < 0,
                                   torch.sign(delta) * torch.minimum(delta.abs(), self.integral.abs()), 0.0)
        delta = torch.where(rotor_saturated, unwind_delta, delta)
        # 退饱和只消减已有 I，不把被限幅的前馈“存成”相反方向的积分。
        decay = min(self.config.antiwindup_gain * self.dt, 1.0)
        if self.config.version == "velocity_pid_v2":
            # 前馈造成的短期限幅只冻结同向积分，保留抵消阻力所需的既有 I。
            # 只有反馈本身也在同一方向超限才回退，且不超过实际总输出的超限量。
            feedback_excess = self._feedback_excess
            excess = torch.where(excess * feedback_excess > 0,
                                 feedback_excess.sign() * torch.minimum(excess.abs(), feedback_excess.abs()), 0.0)
            self._feedback_excess = None
        removal = torch.where(self.integral * excess > 0,
                              torch.sign(self.integral) * torch.minimum(excess.abs() * decay, self.integral.abs()), 0.0)
        if self.config.version == "velocity_pid_v1":
            removal = torch.where(rotor_saturated, self.integral * decay, removal)
        # 混控仅提供“某电机触边”，无法判断哪个平移轴缺推力；v2 不据此全轴清除 I。
        self.integral_removal.copy_(removal)
        updated = self.integral - removal + delta
        # 条件积分与退饱和同时生效时也不能越过零，在电机触边期间反向重新累积。
        updated = torch.where(rotor_saturated,
                              torch.sign(self.integral) * (torch.sign(self.integral) * updated).clamp_min(0), updated)
        updated = updated.clamp(-self.integral_limit, self.integral_limit)
        if active_mask is not None:
            updated = torch.where(active_mask.expand_as(updated), updated, 0.0)
        self.integral.copy_(updated)


class VelocityPIDController(nn.Module):
    """包装原飞控；默认只改变追踪机 index 0，目标机保留原 P + 前馈。"""
    def __init__(self, inner, *, dt: float, config: VelocityPIDConfig | Mapping | None = None):
        super().__init__()
        self.config = config if isinstance(config, VelocityPIDConfig) else VelocityPIDConfig.from_mapping(config)
        self.original_acceleration_limit_xy = float(inner.acceleration_limit_xy)
        # 显式覆盖仅作用于私有副本：不能污染 A/B 的原控制器或共享机型对象。
        self.inner = copy.deepcopy(inner) if self.config.acceleration_limit_xy is not None else inner
        if self.config.acceleration_limit_xy is not None:
            self.inner.acceleration_limit_xy = max(self.original_acceleration_limit_xy,
                                                   self.config.acceleration_limit_xy)
        limits = {name: getattr(self.inner, name) for name in (
            "gravity_magnitude", "acceleration_limit_xy", "acceleration_limit_up",
            "acceleration_limit_down", "max_tilt_rad")}
        if self.config.acceleration_limit_xy is not None:
            limits["acceleration_limit_xy"] = self.config.acceleration_limit_xy
        self.pid = VelocityPID(self.config, dt=dt, **limits)

    def reset(self, env_ids=None):
        self.pid.reset(env_ids)

    def process_rl_actions(self, actions):
        return self.inner.process_rl_actions(actions)

    @torch.no_grad()
    def compute(self, root_state, target_pos=None, target_vel=None, target_acc=None,
                target_yaw=None, body_rate=False, target_yaw_rate=None):
        del target_pos
        if root_state.ndim != 3 or root_state.shape[-1] != 13:
            raise ValueError("root_state 必须为 [env, drone, 13]")
        velocity = root_state[..., 7:10]
        if max(self.config.controlled_drone_indices) >= velocity.shape[1]:
            raise ValueError("controlled_drone_indices 超过当前 drone 数量")
        reference = torch.zeros_like(velocity) if target_vel is None else target_vel.expand_as(velocity)
        feedforward = torch.zeros_like(velocity) if target_acc is None else target_acc.expand_as(velocity)
        acceleration = self.pid.compute(velocity, reference, feedforward)
        active = torch.zeros_like(velocity[..., :1], dtype=torch.bool)
        active[:, self.config.controlled_drone_indices, :] = True
        original_acceleration = (reference - velocity) * self.inner.velocity_gain + feedforward
        original_limited = self.pid.limit_acceleration(
            original_acceleration, acceleration_limit_xy=self.original_acceleration_limit_xy)
        acceleration = torch.where(active, acceleration, original_limited)
        # 令旧速度误差为零，避免重复加 P；原姿态、角速度环及电机混控继续执行。
        commands = self.inner.compute(root_state, target_vel=velocity, target_acc=acceleration,
                                      target_yaw=target_yaw, body_rate=body_rate,
                                      target_yaw_rate=target_yaw_rate)
        saturated = (commands.abs() >= 1.0 - 1e-6).any(dim=-1, keepdim=True)
        self.pid.update_integral(rotor_saturated=saturated, active_mask=active)
        return commands
