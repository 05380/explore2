"""GPU-resident observed maps and rule-only responsibility scheduling.

The mapper consumes only depth and vehicle poses.  Scene truth never enters
the policy map.  A compact region-id grid belongs to the rule scheduler: it
assigns work but does not select a local viewpoint or a flight path.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .batched_raycast_depth import pinhole_rays_body
from .independent_worlds import normalize_world_ids


UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def _rotate_many(quaternions: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    xyz = quaternions[:, None, 1:]
    expanded = vectors[None].expand(len(quaternions), -1, -1)
    t = 2.0 * torch.linalg.cross(xyz.expand_as(expanded), expanded, dim=-1)
    return expanded + quaternions[:, None, :1] * t + torch.linalg.cross(xyz.expand_as(t), t, dim=-1)


class GpuObservedSwarmMap:
    """One batched ZYX map tensor per independent swarm world."""

    def __init__(
        self,
        num_worlds: int,
        agents_per_world: int,
        camera: Mapping[str, object],
        *,
        size_m: Sequence[float] = (150.0, 150.0, 5.0),
        resolution_m: float = 0.5,
        pixel_stride: int = 4,
        free_evidence: int = -1,
        occupied_evidence: int = 2,
        evidence_limit: int = 6,
        responsibility_layout: str = "grid",
        responsibility_grid: Sequence[int] = (4, 4),
        responsibility_regions: int | None = None,
        responsibility_reference_radius_m: float | None = None,
        responsibility_coverage_mode: str = "voxel_volume",
        hit_surface_epsilon_m: float = 0.0,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.worlds, self.agents = int(num_worlds), int(agents_per_world)
        self.device = torch.device(device)
        self.resolution = float(resolution_m)
        # Opt-in surface-side convention. Historical checkpoints retain eps=0;
        # a positive epsilon puts an exact boundary hit just inside the solid.
        self.hit_surface_epsilon_m = float(hit_surface_epsilon_m)
        if not math.isfinite(self.hit_surface_epsilon_m) or not 0.0 <= self.hit_surface_epsilon_m < .01 * self.resolution:
            raise ValueError("hit_surface_epsilon_m must be finite, nonnegative and below 1% of voxel size")
        self.pixel_stride = int(pixel_stride)
        self.free_evidence, self.occupied_evidence = int(free_evidence), int(occupied_evidence)
        self.evidence_limit = int(evidence_limit)
        size = torch.as_tensor(size_m, dtype=torch.float32, device=self.device)
        if self.worlds < 1 or self.agents < 1 or size.shape != (3,) or self.resolution <= 0.0:
            raise ValueError("invalid batched map dimensions")
        cells_xyz = torch.round(size / self.resolution).to(torch.long)
        if not torch.allclose(cells_xyz.float() * self.resolution, size):
            raise ValueError("map size must be divisible by resolution")
        self.shape_zyx = (int(cells_xyz[2]), int(cells_xyz[1]), int(cells_xyz[0]))
        self.volume = math.prod(self.shape_zyx)
        self.origin_xyz = torch.tensor(
            [-0.5 * float(size[0]), -0.5 * float(size[1]), 0.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.size_xyz = size
        self.responsibility_layout = str(responsibility_layout)
        grid = tuple(int(value) for value in responsibility_grid)
        if len(grid) != 2 or min(grid) < 1:
            raise ValueError("responsibility_grid must contain two positive dimensions")
        self.responsibility_grid = grid
        self.num_regions = int(
            responsibility_regions if responsibility_regions is not None else grid[0] * grid[1]
        )
        if self.num_regions < 1:
            raise ValueError("responsibility_regions must be positive")
        if self.responsibility_layout == "grid" and grid[0] * grid[1] != self.num_regions:
            raise ValueError("grid responsibility dimensions must multiply to responsibility_regions")
        if self.responsibility_layout not in {"grid", "radial_sectors"}:
            raise ValueError("responsibility_layout must be grid or radial_sectors")
        self.responsibility_coverage_mode = str(responsibility_coverage_mode)
        if self.responsibility_coverage_mode not in {"voxel_volume", "horizontal_columns"}:
            raise ValueError(
                "responsibility_coverage_mode must be voxel_volume or horizontal_columns"
            )
        default_radius = 0.30 * float(torch.min(size[:2]))
        self.responsibility_reference_radius_m = float(
            default_radius
            if responsibility_reference_radius_m is None
            else responsibility_reference_radius_m
        )
        if not 0.0 < self.responsibility_reference_radius_m < 0.5 * float(torch.min(size[:2])):
            raise ValueError("responsibility reference radius must lie inside the map")
        if self.pixel_stride < 1 or min(abs(self.free_evidence), self.occupied_evidence, self.evidence_limit) < 1:
            raise ValueError("invalid map fusion settings")
        self.camera = dict(camera)
        self.is_lidar = camera.get('type') == 'mid360_lidar_v1'
        if self.is_lidar:
            self.near, self.far = float(camera['min_range_m']), float(camera['max_range_m'])
            self.fusion_chunk_rays = int(camera['fusion_chunk_rays'])
        else:
            full_rays = pinhole_rays_body(camera, device=self.device).reshape(
                int(camera["height"]), int(camera["width"]), 3
            )
            self.rays_body = full_rays[:: self.pixel_stride, :: self.pixel_stride].reshape(-1, 3)
            forward = torch.as_tensor(camera["forward_axis_body"], dtype=torch.float32, device=self.device)
            forward /= torch.linalg.vector_norm(forward)
            self.axial_scale = self.rays_body @ forward
            self.mount_body = torch.as_tensor(
                camera["mount_position_body_m"], dtype=torch.float32, device=self.device
            )
            self.near, self.far = float(camera["min_depth_m"]), float(camera["max_depth_m"])
        self.score = torch.zeros(self.worlds, *self.shape_zyx, dtype=torch.int8, device=self.device)
        self.state = torch.full_like(self.score, UNKNOWN)
        # An episode-local horizontal novelty ledger. Classification can move
        # through UNKNOWN again; that must not create first-seen area twice.
        self.seen_columns = torch.zeros(
            self.worlds, *self.shape_zyx[1:], dtype=torch.bool, device=self.device
        )
        self.seen_free_voxels = torch.zeros_like(self.state, dtype=torch.bool)
        self.map_epoch = torch.zeros(self.worlds, dtype=torch.long, device=self.device)
        self.region_ids, self.region_centers_xy = self._make_regions()

    def _make_regions(self) -> tuple[torch.Tensor, torch.Tensor]:
        z, y, x = self.shape_zyx
        if self.responsibility_layout == "grid":
            rows, columns = self.responsibility_grid
            x_region = torch.div(
                torch.arange(x, device=self.device) * columns, x, rounding_mode="floor"
            ).clamp_max(columns - 1)
            y_region = torch.div(
                torch.arange(y, device=self.device) * rows, y, rounding_mode="floor"
            ).clamp_max(rows - 1)
            ids = y_region[:, None] * columns + x_region[None, :]
            x_centers = (
                -0.5 * self.size_xyz[0]
                + (torch.arange(columns, device=self.device) + 0.5) * self.size_xyz[0] / columns
            )
            y_centers = (
                -0.5 * self.size_xyz[1]
                + (torch.arange(rows, device=self.device) + 0.5) * self.size_xyz[1] / rows
            )
            yy, xx = torch.meshgrid(y_centers, x_centers, indexing="ij")
            centers = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        else:
            x_coord = self.origin_xyz[0] + (torch.arange(x, device=self.device) + 0.5) * self.resolution
            y_coord = self.origin_xyz[1] + (torch.arange(y, device=self.device) + 0.5) * self.resolution
            yy, xx = torch.meshgrid(y_coord, x_coord, indexing="ij")
            sector_width = 2.0 * math.pi / self.num_regions
            # Sector zero is centred on +X. Adding half a sector makes the
            # boundary convention symmetric around every reference direction.
            angles = torch.remainder(torch.atan2(yy, xx) + 0.5 * sector_width, 2.0 * math.pi)
            ids = torch.floor(angles / sector_width).to(torch.long).clamp_max(self.num_regions - 1)
            center_angles = torch.arange(self.num_regions, device=self.device) * sector_width
            centers = self.responsibility_reference_radius_m * torch.stack(
                (torch.cos(center_angles), torch.sin(center_angles)), dim=-1
            )
        return ids[None].expand(z, -1, -1).to(torch.int16), centers.to(torch.float32)

    def reset_indices(self, world_ids: Iterable[int]) -> None:
        ids = normalize_world_ids(world_ids, self.worlds)
        if not ids:
            return
        self.score[ids] = 0
        self.state[ids] = UNKNOWN
        self.seen_columns[ids] = False
        self.seen_free_voxels[ids] = False
        self.map_epoch[ids] += 1

    def _linear_cells(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xyz = torch.floor((points - self.origin_xyz) / self.resolution).to(torch.long)
        limits = torch.tensor(
            [self.shape_zyx[2], self.shape_zyx[1], self.shape_zyx[0]],
            device=self.device,
        )
        inside = ((xyz >= 0) & (xyz < limits)).all(dim=-1)
        linear = xyz[..., 2] * (self.shape_zyx[1] * self.shape_zyx[2]) + xyz[..., 1] * self.shape_zyx[2] + xyz[..., 0]
        return linear, inside

    def fuse(
        self,
        axial_depth: torch.Tensor,
        positions_local: torch.Tensor,
        quaternions_wxyz: torch.Tensor,
        *,
        active_region_ids: torch.Tensor | None = None,
        world_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse all W x A cameras in one vectorized device pass."""
        depth = torch.as_tensor(axial_depth, dtype=torch.float32, device=self.device)
        positions = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        quaternions = torch.as_tensor(quaternions_wxyz, dtype=torch.float32, device=self.device)
        expected_depth = (self.worlds, self.agents, int(self.camera["height"]), int(self.camera["width"]))
        if tuple(depth.shape) != expected_depth or tuple(positions.shape) != (self.worlds, self.agents, 3):
            raise ValueError("depth/position batch does not match map worlds and agents")
        if tuple(quaternions.shape) != (self.worlds, self.agents, 4):
            raise ValueError("quaternion batch does not match map worlds and agents")
        sensors = self.worlds * self.agents
        if world_mask is None:
            world_mask = torch.ones(self.worlds, dtype=torch.bool, device=self.device)
        world_mask = torch.as_tensor(world_mask, dtype=torch.bool, device=self.device)
        if tuple(world_mask.shape) != (self.worlds,):
            raise ValueError("world_mask must have shape [world]")
        sensor_world_enabled = world_mask[:, None].expand(-1, self.agents).reshape(sensors)
        quaternion_flat = quaternions.reshape(sensors, 4)
        quaternion_flat = quaternion_flat / torch.linalg.vector_norm(quaternion_flat, dim=-1, keepdim=True)
        directions = _rotate_many(quaternion_flat, self.rays_body)
        camera_positions = positions.reshape(sensors, 3) + _rotate_many(
            quaternion_flat, self.mount_body[None]
        )[:, 0]
        sampled = depth[..., :: self.pixel_stride, :: self.pixel_stride].reshape(sensors, -1)
        scale = self.axial_scale[None]
        hit = torch.isfinite(sampled) & (sampled >= self.near) & (sampled <= self.far)
        miss = torch.isposinf(sampled) | (torch.isfinite(sampled) & (sampled > self.far))
        valid_ray = (hit | miss) & sensor_world_enabled[:, None]
        hit &= sensor_world_enabled[:, None]
        radial_end = torch.where(hit, sampled / scale, self.far / scale)

        sample_step = 0.5 * self.resolution
        maximum_radial = self.far / float(self.axial_scale.min())
        distances = torch.arange(
            self.near, maximum_radial + 0.5 * sample_step, sample_step,
            dtype=torch.float32, device=self.device,
        )
        before_endpoint = distances[None, None, :] < (radial_end[..., None] - 0.25 * self.resolution)
        free_valid = valid_ray[..., None] & before_endpoint
        points = camera_positions[:, None, None, :] + directions[:, :, None, :] * distances[None, None, :, None]
        free_cells, free_inside = self._linear_cells(points)
        sensor_ids = torch.arange(sensors, device=self.device)[:, None, None].expand_as(free_cells)
        free_selector = free_valid & free_inside
        free_agent = torch.zeros(sensors * self.volume, dtype=torch.bool, device=self.device)
        free_agent.scatter_(0, (sensor_ids[free_selector] * self.volume + free_cells[free_selector]), True)
        free_agent = free_agent.reshape(sensors, self.volume)

        endpoints = camera_positions[:, None, :] + directions * radial_end[..., None]
        occupied_cells, occupied_inside = self._linear_cells(
            endpoints + self.hit_surface_epsilon_m * directions)
        occupied_selector = hit & occupied_inside
        occupied_agent_flat = torch.zeros(sensors * self.volume, dtype=torch.bool, device=self.device)
        ray_sensor_ids = torch.arange(sensors, device=self.device)[:, None].expand_as(occupied_cells)
        occupied_agent_flat.scatter_(
            0,
            (ray_sensor_ids[occupied_selector] * self.volume + occupied_cells[occupied_selector]).reshape(-1),
            True,
        )
        occupied_agent = occupied_agent_flat.reshape(sensors, self.volume)
        return self._commit_ray_evidence(free_agent, occupied_agent, valid_ray, hit,
                                         world_mask, active_region_ids)

    def fuse_lidar(self, starts, directions, ranges, *, active_region_ids=None, world_mask=None,
                   occupied_endpoints=None):
        """Integrate timed radial returns. NaN/Inf rays never clear unknown space.

        Origins are already transformed using each point's acquisition pose;
        using the current vehicle pose here would introduce motion distortion.
        """
        if not self.is_lidar:
            raise ValueError('lidar rays require a lidar-configured map')
        if starts.shape != directions.shape or starts.shape[:2] != (self.worlds, self.agents) or starts.shape[-1] != 3 or ranges.shape != starts.shape[:-1]:
            raise ValueError('lidar expects [world,agent,ray,3] origins/directions and radial ranges')
        sensors = self.worlds*self.agents
        if world_mask is None:
            world_mask = torch.ones(self.worlds, dtype=torch.bool, device=self.device)
        world_mask = torch.as_tensor(world_mask, device=self.device, dtype=torch.bool)
        if world_mask.shape != (self.worlds,):
            raise ValueError('invalid lidar world mask')
        start, direction = starts.reshape(sensors, -1, 3), directions.reshape(sensors, -1, 3)
        radial = ranges.reshape(sensors, -1)
        if occupied_endpoints is not None and occupied_endpoints.shape != ranges.shape:
            raise ValueError('occupied_endpoints must match lidar ranges')
        endpoint_mask = (torch.ones_like(radial, dtype=torch.bool) if occupied_endpoints is None
                         else occupied_endpoints.to(device=self.device, dtype=torch.bool).reshape_as(radial))
        hit = torch.isfinite(radial) & (radial >= self.near) & (radial <= self.far)
        hit &= torch.isfinite(start).all(-1) & torch.isfinite(direction).all(-1)
        hit &= world_mask[:, None, None].expand(self.worlds, self.agents, radial.shape[-1]).reshape_as(hit)
        free_agent = torch.zeros(sensors, self.volume, dtype=torch.bool, device=self.device)
        occupied_agent = torch.zeros_like(free_agent)
        distances = torch.arange(self.near, self.far, .5*self.resolution, device=self.device)
        for offset in range(0, radial.shape[-1], self.fusion_chunk_rays):
            sl = slice(offset, offset+self.fusion_chunk_rays)
            end = torch.nan_to_num(radial[:, sl], nan=0., posinf=0., neginf=0.)
            valid = hit[:, sl]
            points = start[:, sl, None, :] + direction[:, sl, None, :]*distances[None, None, :, None]
            cells, inside = self._linear_cells(points)
            select = valid[..., None] & inside & (distances[None, None] < end[..., None]-.25*self.resolution)
            sid = torch.arange(sensors, device=self.device)[:, None, None].expand_as(cells)
            free_agent.view(-1).scatter_(0, sid[select]*self.volume+cells[select], True)
            endpoints = start[:, sl] + direction[:, sl]*(end+self.hit_surface_epsilon_m)[..., None]
            cells, inside = self._linear_cells(endpoints)
            select = valid & inside & endpoint_mask[:, sl]
            sid = torch.arange(sensors, device=self.device)[:, None].expand_as(cells)
            occupied_agent.view(-1).scatter_(0, sid[select]*self.volume+cells[select], True)
        return self._commit_ray_evidence(free_agent, occupied_agent, hit, hit,
                                         world_mask, active_region_ids)

    def _commit_ray_evidence(self, free_agent, occupied_agent, valid_ray, hit, world_mask, active_region_ids):
        free_agent &= ~occupied_agent
        free_world = free_agent.reshape(self.worlds, self.agents, self.volume).any(1)
        occupied_world = occupied_agent.reshape(self.worlds, self.agents, self.volume).any(1)
        free_world &= ~occupied_world
        free_world &= world_mask[:, None]
        occupied_world &= world_mask[:, None]

        old_state = self.state.reshape(self.worlds, self.volume).clone()
        score = self.score.reshape(self.worlds, self.volume)
        score.add_(free_world.to(torch.int8) * self.free_evidence)
        score.add_(occupied_world.to(torch.int8) * self.occupied_evidence)
        score.clamp_(-self.evidence_limit, self.evidence_limit)
        new_state = torch.full_like(score, UNKNOWN)
        new_state[score <= -1] = FREE
        new_state[score >= self.occupied_evidence] = OCCUPIED
        self.state.copy_(new_state.reshape_as(self.state))
        newly_observed = (old_state == UNKNOWN) & (new_state != UNKNOWN)
        agent_observed = (free_agent | occupied_agent).reshape(self.worlds, self.agents, self.volume)
        attributed = agent_observed & newly_observed[:, None, :]
        first_free = (new_state == FREE) & ~self.seen_free_voxels.reshape(self.worlds, self.volume)
        self.seen_free_voxels |= (self.state == FREE)
        attributed_free = agent_observed & first_free[:, None]
        known_columns = (self.state != UNKNOWN).any(dim=1)
        new_columns = known_columns & ~self.seen_columns
        self.seen_columns |= known_columns
        attributed_columns = agent_observed.reshape(
            self.worlds, self.agents, *self.shape_zyx
        ).any(dim=2) & new_columns[:, None]
        if active_region_ids is None:
            assigned_new = attributed.sum(dim=-1)
            assigned_new_columns = attributed_columns.sum(dim=(-2, -1))
            assigned_new_free = attributed_free.sum(-1)
        else:
            active = torch.as_tensor(active_region_ids, dtype=torch.long, device=self.device)
            if tuple(active.shape) != (self.worlds, self.agents):
                raise ValueError("active_region_ids must have shape [world,agent]")
            region_flat = self.region_ids.reshape(1, 1, self.volume)
            assigned_new = (attributed & (region_flat == active[:, :, None])).sum(dim=-1)
            assigned_new_free = (attributed_free & (region_flat == active[:, :, None])).sum(-1)
            assigned_new_columns = (
                attributed_columns
                & (self.region_ids[0][None, None] == active[:, :, None, None])
            ).sum(dim=(-2, -1))
        return {
            "assigned_new_voxels": assigned_new.to(torch.float32),
            "team_unique_new_voxels": newly_observed.sum(dim=-1).to(torch.float32),
            "assigned_new_columns": assigned_new_columns.to(torch.float32),
            'assigned_new_free_voxels': assigned_new_free.float(),
            'team_unique_new_free_voxels': first_free.sum(-1).float(),
            "team_unique_new_columns": new_columns.sum(dim=(-2, -1)).to(torch.float32),
            "valid_rays": valid_ray.sum(dim=-1).reshape(self.worlds, self.agents),
            "hit_rays": hit.sum(dim=-1).reshape(self.worlds, self.agents),
        }

    def frontier_mask(self) -> torch.Tensor:
        unknown = self.state == UNKNOWN
        padded = F.pad(unknown, (1, 1, 1, 1, 1, 1), value=False)
        adjacent = (
            padded[:, 1:-1, 1:-1, :-2] | padded[:, 1:-1, 1:-1, 2:]
            | padded[:, 1:-1, :-2, 1:-1] | padded[:, 1:-1, 2:, 1:-1]
            | padded[:, :-2, 1:-1, 1:-1] | padded[:, 2:, 1:-1, 1:-1]
        )
        return (self.state == FREE) & adjacent

    def safe_mask(self, clearance_m: float) -> torch.Tensor:
        radius = int(math.ceil(float(clearance_m) / self.resolution))
        if radius < 0:
            raise ValueError("clearance must be non-negative")
        blocked = (self.state != FREE).to(torch.float32).unsqueeze(1)
        if radius:
            blocked = F.pad(blocked, (radius,) * 6, value=1.0)
            blocked = F.max_pool3d(blocked, kernel_size=2 * radius + 1, stride=1)
        return blocked.squeeze(1) == 0.0

    def inflated_occupied_mask(self, clearance_m: float) -> torch.Tensor:
        """Known occupied cells dilated by the requested physical clearance.

        Unlike :meth:`safe_mask`, unknown cells remain unblocked.  This makes
        the result suitable as an actor feature: it exposes the safety margin
        around observed obstacles without telling an exploration policy that
        every unseen cell is an obstacle.
        """
        radius = int(math.ceil(float(clearance_m) / self.resolution))
        if radius < 0:
            raise ValueError("clearance must be non-negative")
        occupied = (self.state == OCCUPIED).to(torch.float32).unsqueeze(1)
        if radius:
            occupied = F.max_pool3d(
                occupied, kernel_size=2 * radius + 1, stride=1, padding=radius
            )
        return occupied.squeeze(1) > 0.0

    def region_coverage(self) -> torch.Tensor:
        if self.responsibility_coverage_mode == "horizontal_columns":
            known = (self.state != UNKNOWN).any(dim=1).float()
            multiplier = 1
        else:
            known = (self.state != UNKNOWN).sum(dim=1).float()
            multiplier = self.shape_zyx[0]
        ids = self.region_ids[0].long()
        return torch.stack([(known * (ids == r)).sum((1,2)) /
                            ((ids == r).sum().clamp_min(1) * multiplier)
                            for r in range(self.num_regions)], -1)

    def local_features(
        self,
        positions_local: torch.Tensor,
        yaws_rad: torch.Tensor,
        active_region_ids: torch.Tensor,
        *,
        shape_zyx: Sequence[int] = (8, 32, 32),
        obstacle_inflation_m: float = 0.0,
        flight_bounds=None,
    ) -> torch.Tensor:
        """Body-yaw-aligned crops: unknown/free/inflated obstacle/task/peer."""
        positions = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        yaws = torch.as_tensor(yaws_rad, dtype=torch.float32, device=self.device)
        active = torch.as_tensor(active_region_ids, dtype=torch.long, device=self.device)
        if tuple(positions.shape) != (self.worlds, self.agents, 3) or tuple(yaws.shape) != (self.worlds, self.agents):
            raise ValueError("invalid local-feature poses")
        crop_z, crop_y, crop_x = (int(value) for value in shape_zyx)
        forward = (torch.arange(crop_x, device=self.device) - (crop_x - 1) / 2.0) * self.resolution
        left = (torch.arange(crop_y, device=self.device) - (crop_y - 1) / 2.0) * self.resolution
        zz = torch.arange(crop_z, device=self.device) - (crop_z - 1) / 2.0
        left_grid, forward_grid = torch.meshgrid(left, forward, indexing="ij")
        cosine, sine = torch.cos(yaws)[..., None, None], torch.sin(yaws)[..., None, None]
        dx = cosine * forward_grid - sine * left_grid
        dy = sine * forward_grid + cosine * left_grid
        center = torch.floor((positions - self.origin_xyz) / self.resolution).to(torch.long)
        xx = center[..., 0, None, None] + torch.round(dx / self.resolution).to(torch.long)
        yy = center[..., 1, None, None] + torch.round(dy / self.resolution).to(torch.long)
        zi = center[..., 2, None] + torch.round(zz).to(torch.long)
        xx = xx[:, :, None].expand(-1, -1, crop_z, -1, -1)
        yy = yy[:, :, None].expand_as(xx)
        zi = zi[:, :, :, None, None].expand_as(xx)
        valid = (
            (xx >= 0) & (xx < self.shape_zyx[2]) & (yy >= 0) & (yy < self.shape_zyx[1])
            & (zi >= 0) & (zi < self.shape_zyx[0])
        )
        world = torch.arange(self.worlds, device=self.device)[:, None, None, None, None].expand_as(xx)
        sampled = self.state[
            world, zi.clamp(0, self.shape_zyx[0] - 1), yy.clamp(0, self.shape_zyx[1] - 1),
            xx.clamp(0, self.shape_zyx[2] - 1)
        ]
        sampled = torch.where(valid, sampled, torch.full_like(sampled, UNKNOWN))
        inflated_occupied = self.inflated_occupied_mask(obstacle_inflation_m)
        occupied_sample = inflated_occupied[
            world, zi.clamp(0, self.shape_zyx[0] - 1), yy.clamp(0, self.shape_zyx[1] - 1),
            xx.clamp(0, self.shape_zyx[2] - 1)
        ] & valid
        region = self.region_ids[
            zi.clamp(0, self.shape_zyx[0] - 1), yy.clamp(0, self.shape_zyx[1] - 1),
            xx.clamp(0, self.shape_zyx[2] - 1)
        ]
        teammate_flat = torch.zeros(self.worlds * self.volume, dtype=torch.float32, device=self.device)
        agent_cells, inside = self._linear_cells(positions)
        worlds = torch.arange(self.worlds, device=self.device)[:, None].expand_as(agent_cells)
        teammate_flat.scatter_(0, (worlds[inside] * self.volume + agent_cells[inside]).reshape(-1), 1.0)
        teammate = F.max_pool3d(
            teammate_flat.reshape(self.worlds, 1, *self.shape_zyx), kernel_size=3, stride=1, padding=1
        ).squeeze(1)
        teammate_sample = teammate[
            world, zi.clamp(0, self.shape_zyx[0] - 1), yy.clamp(0, self.shape_zyx[1] - 1),
            xx.clamp(0, self.shape_zyx[2] - 1)
        ] * valid
        if flight_bounds is None:
            return torch.stack(((sampled==UNKNOWN).float(),(sampled==FREE).float(),occupied_sample.float(),
                ((region==active[:,:,None,None,None])&valid).float(),teammate_sample),dim=2)
        lower,upper=(torch.as_tensor(v,device=self.device) for v in flight_bounds)
        physical_xyz=self.origin_xyz+torch.stack((xx,yy,zi),-1).float()*self.resolution+self.resolution*.5
        allowed=valid&((physical_xyz>=lower)&(physical_xyz<=upper)).all(-1)
        # Outside the map is a known task boundary, not an exploration opportunity.
        # No boundary cell is fused into the sensor map or coverage denominator.
        return torch.stack(((sampled==UNKNOWN).float()*valid,(sampled==FREE).float()*valid,
            (occupied_sample|~allowed).float(),((region==active[:,:,None,None,None])&valid).float(),
            teammate_sample,allowed.float()),dim=2)


class ResponsibilityScheduler:
    """One home region per agent plus nearest incomplete-region support."""

    def __init__(
        self,
        worlds: int,
        agents: int = 16,
        completion_threshold: float = 0.90,
        region_centers_xy: torch.Tensor | None = None,
        device="cuda:0",
    ):
        if agents < 2 or not 0.0 < completion_threshold <= 1.0:
            raise ValueError("the scheduler requires at least two agents and a valid threshold")
        self.worlds, self.agents = int(worlds), int(agents)
        self.device = torch.device(device)
        self.completion_threshold = float(completion_threshold)
        if region_centers_xy is None:
            side = int(round(math.sqrt(self.agents)))
            if side * side != self.agents:
                raise ValueError("non-square agent counts require explicit region centers")
            axis = torch.linspace(-56.25, 56.25, side, device=self.device)
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            region_centers_xy = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        self.region_centers_xy = torch.as_tensor(
            region_centers_xy, dtype=torch.float32, device=self.device
        )
        if tuple(self.region_centers_xy.shape) != (self.agents, 2):
            raise ValueError("one [x,y] responsibility-region center is required per agent")
        self.home_region = torch.arange(agents, device=self.device).expand(worlds, -1).clone()
        self.active_region = self.home_region.clone()
        self.supporting = torch.zeros(worlds, agents, dtype=torch.bool, device=self.device)

    def reset_indices(self, world_ids: Iterable[int]) -> None:
        ids = normalize_world_ids(world_ids, self.worlds)
        if ids:
            self.active_region[ids] = self.home_region[ids]
            self.supporting[ids] = False

    def update(self, coverage: torch.Tensor, positions_local: torch.Tensor) -> torch.Tensor:
        coverage = torch.as_tensor(coverage, dtype=torch.float32, device=self.device)
        positions = torch.as_tensor(positions_local, dtype=torch.float32, device=self.device)
        if tuple(coverage.shape) != (self.worlds, self.agents) or tuple(positions.shape) != (
            self.worlds, self.agents, 3
        ):
            raise ValueError("scheduler tensors have invalid shapes")
        incomplete = coverage < self.completion_threshold
        for world in range(self.worlds):
            for agent in range(self.agents):
                home = int(self.home_region[world, agent])
                if incomplete[world, home]:
                    self.active_region[world, agent] = home
                    self.supporting[world, agent] = False
                    continue
                candidates = torch.nonzero(incomplete[world], as_tuple=False).flatten()
                if not len(candidates):
                    self.active_region[world, agent] = home
                    self.supporting[world, agent] = False
                    continue
                distances = torch.linalg.vector_norm(
                    self.region_centers_xy[candidates] - positions[world, agent, :2], dim=-1
                )
                # Prefer nearby regions; lower coverage resolves similar-distance ties.
                score = distances + 10.0 * coverage[world, candidates]
                self.active_region[world, agent] = candidates[torch.argmin(score)]
                self.supporting[world, agent] = True
        return self.active_region.clone()

