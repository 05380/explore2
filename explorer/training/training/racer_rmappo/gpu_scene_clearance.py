"""Batched analytic clearance for simulation rewards and safety audits."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch


class GpuStaticSceneClearance:
    """Conservative sphere-to-box/cylinder surface gaps for W x A positions."""

    def __init__(
        self,
        layouts: Sequence[Sequence[Mapping[str, object]]],
        vehicle_dimensions_m: Sequence[float],
        *,
        device: str | torch.device,
    ) -> None:
        self.device = torch.device(device)
        self.worlds = len(layouts)
        self.vehicle_radius = 0.5 * math.sqrt(sum(float(v) ** 2 for v in vehicle_dimensions_m))
        self.items = []
        maximum = max((len(row) for row in layouts), default=0)
        centers = torch.zeros(self.worlds, maximum, 3, device=self.device)
        sizes = torch.ones_like(centers)
        yaws = torch.zeros(self.worlds, maximum, device=self.device)
        cylinders = torch.zeros(self.worlds, maximum, dtype=torch.bool, device=self.device)
        valid = torch.zeros_like(cylinders)
        for world, row in enumerate(layouts):
            for index, item in enumerate(row):
                shape = str(item.get("shape", "box"))
                if shape not in ("box", "cylinder"):
                    raise ValueError(f"unsupported clearance obstacle: {shape}")
                centers[world, index] = torch.tensor(item["position_m"], device=self.device)
                sizes[world, index] = torch.tensor(item["size_m"], device=self.device)
                yaws[world, index] = float(item.get("yaw_rad", 0.0))
                cylinders[world, index] = shape == "cylinder"
                valid[world, index] = True
        self.centers, self.sizes, self.yaws = centers, sizes, yaws
        self.cylinders, self.valid = cylinders, valid

    def surface_gap(self, positions_local: torch.Tensor) -> torch.Tensor:
        position = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        if position.ndim != 3 or position.shape[0] != self.worlds or position.shape[-1] != 3:
            raise ValueError("positions must have shape [world,agent,3]")
        delta = position[:, :, None, :] - self.centers[:, None, :, :]
        cosine, sine = torch.cos(self.yaws)[:, None, :], torch.sin(self.yaws)[:, None, :]
        local_x = cosine * delta[..., 0] + sine * delta[..., 1]
        local_y = -sine * delta[..., 0] + cosine * delta[..., 1]
        local_z = delta[..., 2]
        box_q = torch.stack((local_x, local_y, local_z), dim=-1).abs() - 0.5 * self.sizes[:, None]
        box_distance = torch.linalg.vector_norm(box_q.clamp_min(0.0), dim=-1) + box_q.max(dim=-1).values.clamp_max(0.0)
        radial = torch.sqrt((local_x / (0.5 * self.sizes[:, None, :, 0])) ** 2 +
                            (local_y / (0.5 * self.sizes[:, None, :, 1])) ** 2)
        # Elliptical cylinders use the smaller radius to keep this lower bound conservative.
        radius = 0.5 * torch.minimum(self.sizes[:, None, :, 0], self.sizes[:, None, :, 1])
        cylinder_q = torch.stack(((radial - 1.0) * radius, local_z.abs() - 0.5 * self.sizes[:, None, :, 2]), dim=-1)
        cylinder_distance = torch.linalg.vector_norm(cylinder_q.clamp_min(0.0), dim=-1) + cylinder_q.max(dim=-1).values.clamp_max(0.0)
        distance = torch.where(self.cylinders[:, None], cylinder_distance, box_distance)
        distance = distance.masked_fill(~self.valid[:, None], float("inf"))
        return distance.min(dim=-1).values - self.vehicle_radius

    def predictive_surface_gap(
        self,
        positions_local: torch.Tensor,
        velocities_world: torch.Tensor,
        *,
        horizon_s: float,
        samples: int,
    ) -> torch.Tensor:
        if not math.isfinite(float(horizon_s)) or horizon_s <= 0.0 or int(samples) < 1:
            raise ValueError("invalid predictive clearance horizon/samples")
        position = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        velocity = torch.as_tensor(velocities_world, dtype=torch.float32, device=self.device)
        if position.shape != velocity.shape:
            raise ValueError("predictive clearance position/velocity shapes differ")
        times = torch.linspace(
            float(horizon_s) / int(samples), float(horizon_s), int(samples), device=self.device
        )
        gaps = [self.surface_gap(position)]
        gaps.extend(self.surface_gap(position + time * velocity) for time in times)
        return torch.stack(gaps).amin(dim=0)

    def predictive_command_surface_gap(
        self,
        positions_local: torch.Tensor,
        velocities_world: torch.Tensor,
        command_world: torch.Tensor,
        *,
        command_delay_s: float,
        horizon_s: float,
        samples: int,
    ) -> torch.Tensor:
        """Estimate clearance along measured-velocity then candidate-command motion."""
        if (
            not math.isfinite(float(command_delay_s))
            or command_delay_s < 0.0
            or not math.isfinite(float(horizon_s))
            or horizon_s <= command_delay_s
            or int(samples) < 1
        ):
            raise ValueError("invalid command-conditioned clearance horizon/delay/samples")
        position = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        velocity = torch.as_tensor(velocities_world, dtype=torch.float32, device=self.device)
        command = torch.as_tensor(command_world, dtype=torch.float32, device=self.device)
        if position.shape != velocity.shape or position.shape != command.shape:
            raise ValueError("command-conditioned position/velocity/command shapes differ")
        delay_position = position + float(command_delay_s) * velocity
        remaining = float(horizon_s) - float(command_delay_s)
        times = torch.linspace(
            remaining / int(samples), remaining, int(samples), device=self.device
        )
        gaps = [self.surface_gap(position), self.surface_gap(delay_position)]
        gaps.extend(self.surface_gap(delay_position + time * command) for time in times)
        return torch.stack(gaps).amin(dim=0)

