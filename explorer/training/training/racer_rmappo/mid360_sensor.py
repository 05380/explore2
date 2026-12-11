"""Rolling MID360 surrogate with point-time poses and explicit invalid returns.

The optical envelope is MID360-like; the low-discrepancy pattern is NOT a
reconstruction of Livox's proprietary scanner. No camera or full-scene map is
used as an observation. World geometry is consulted only by ray intersection.
"""
from __future__ import annotations

import math
import torch

from .batched_raycast_depth import combined_static_scene_mesh
from .independent_worlds import normalize_world_ids, PerWorldSensorHistory


def mount_rotation(cfg, *, device='cpu'):
    """Sensor -> body FLU. Positive pitch rotates +X down toward -Z."""
    r, p, y = (math.radians(float(v)) for v in cfg['mount_rpy_deg'])
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                         [-sp, cp*sr, cp*cr]], dtype=torch.float32, device=device)


def rotate(q, v):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1.e-12)
    xyz = q[..., 1:]
    xyz, v = torch.broadcast_tensors(xyz, v)
    t = 2*torch.linalg.cross(xyz, v, dim=-1)
    return v + q[..., :1]*t + torch.linalg.cross(xyz, t, dim=-1)


def scan_directions(indices, cfg):
    # Irrational angular increments avoid repeating one fixed grid each frame.
    n = indices.to(torch.float64) + .5
    az = (torch.remainder(n * .6180339887498949, 1.) * 2-1) * math.pi
    lo, hi = (math.radians(v) for v in cfg['vertical_fov_deg'])
    el = lo + torch.remainder(n * .4142135623730951, 1.) * (hi-lo)
    return torch.stack((el.cos()*az.cos(), el.cos()*az.sin(), el.sin()), -1).float()


def angular_grid(cfg, height, width, *, device):
    az = (torch.arange(width, device=device)+.5)/width*2*math.pi-math.pi
    lo, hi = (math.radians(v) for v in cfg['vertical_fov_deg'])
    el = hi-(torch.arange(height, device=device)+.5)/height*(hi-lo)
    e, a = torch.meshgrid(el, az, indexing='ij')
    rays = torch.stack((e.cos()*a.cos(), e.cos()*a.sin(), e.sin()), -1)
    return rays @ mount_rotation(cfg, device=device).T


def ray_box_distance(starts, directions, center, size):
    """First positive intersection with a solid AABB, including parallel rays."""
    center = torch.as_tensor(center, device=starts.device, dtype=starts.dtype)
    half = torch.as_tensor(size, device=starts.device, dtype=starts.dtype)*.5
    moving = directions.abs() > 1.e-9
    safe = torch.where(moving, directions, torch.ones_like(directions))
    a, b = (center-half-starts)/safe, (center+half-starts)/safe
    lo = torch.where(moving, torch.minimum(a, b), -torch.inf).amax(-1)
    hi = torch.where(moving, torch.maximum(a, b), torch.inf).amin(-1)
    outside_parallel = (~moving & ((starts < center-half) | (starts > center+half))).any(-1)
    valid = ~outside_parallel & (hi >= lo.clamp_min(0))
    return torch.where(valid, lo.clamp_min(0), torch.inf)


def self_blocked(rays_body, cfg):
    start = torch.tensor(cfg['mount_position_body_m'], device=rays_body.device)
    blocked = torch.zeros(rays_body.shape[:-1], dtype=torch.bool, device=rays_body.device)
    for box in cfg['self_occlusion_boxes']:
        blocked |= torch.isfinite(ray_box_distance(start, rays_body, box['center_m'], box['size_m']))
    return blocked


def spherical_range_image(points_sensor, valid, cfg):
    """Nearest return per bin, plus a separate mask. Empty bins remain unknown."""
    width, height = cfg['actor_image_size']
    ranges = points_sensor.norm(dim=-1)
    az = torch.atan2(points_sensor[..., 1], points_sensor[..., 0])
    el = torch.asin((points_sensor[..., 2]/ranges.clamp_min(1.e-9)).clamp(-1, 1))
    lo, hi = (math.radians(v) for v in cfg['vertical_fov_deg'])
    valid = valid & torch.isfinite(ranges) & (ranges >= cfg['min_range_m']) & (ranges <= cfg['max_range_m'])
    valid &= (el >= lo) & (el <= hi)
    col = torch.floor((az+math.pi)/(2*math.pi)*width).long().remainder(width)
    row = torch.floor((hi-el)/(hi-lo)*height).long().clamp(0, height-1)
    result = torch.full((*ranges.shape[:-1], height*width), torch.inf, device=ranges.device)
    result.scatter_reduce_(-1, row*width+col, torch.where(valid, ranges, torch.inf), reduce='amin', include_self=True)
    mask = torch.isfinite(result)
    result = torch.where(mask, result/cfg['max_range_m'], 1.)
    return result.reshape(*ranges.shape[:-1], height, width), mask.reshape(*ranges.shape[:-1], height, width)


class LidarSensorHistory(PerWorldSensorHistory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.depth.fill_(1.)
        self.validity = torch.zeros_like(self.depth)
        w, a, h = self.depth.shape[:3]
        self.scan_poses = torch.zeros(w, a, h, 7, device=self.depth.device)
        self.scan_times = torch.zeros(w, h, device=self.depth.device)
        self.scan_available = torch.zeros(w, h, dtype=torch.bool, device=self.depth.device)

    def reset_indices(self, ids):
        super().reset_indices(ids)
        self.depth[ids] = 1.
        self.validity[ids] = 0.
        self.scan_poses[ids] = 0.
        self.scan_times[ids] = 0.
        self.scan_available[ids] = False

    def append_scan(self, image, validity, fresh, *, poses=None, times=None):
        if (poses is None) != (times is None):
            raise ValueError('scan poses and timestamps must be supplied together')
        self.append(image[:, :, None], fresh)
        ids = torch.nonzero(fresh).flatten()
        self.validity[ids] = torch.cat((self.validity[ids, :, 1:], validity[ids, :, None].float()), 2)
        if poses is not None and times is not None:
            self.scan_poses[ids] = torch.cat((self.scan_poses[ids, :, 1:], poses[ids, :, None]), 2)
            self.scan_times[ids] = torch.cat((self.scan_times[ids, 1:], times[ids, None]), 1)
            self.scan_available[ids] = torch.cat((self.scan_available[ids, 1:],
                torch.ones(len(ids), 1, dtype=torch.bool, device=self.depth.device)), 1)
        else:
            self.scan_poses[ids] = torch.cat((self.scan_poses[ids,:,1:],torch.zeros_like(self.scan_poses[ids,:,:1])),2)
            self.scan_times[ids] = torch.cat((self.scan_times[ids,1:],torch.zeros_like(self.scan_times[ids,:1])),1)
            self.scan_available[ids] = torch.cat((self.scan_available[ids,1:],torch.zeros_like(self.scan_available[ids,:1])),1)

    def relative_metadata(self, state, now, *, distance_scale):
        """Age in seconds, translation in current body axes, relative wxyz.

        Each frame retains its own sensor axes. Full relative body poses plus
        the fixed mount calibration identify inter-frame motion explicitly.
        """
        q = state[..., None, 3:7]
        inv = q.clone(); inv[..., 1:] *= -1
        delta = rotate(inv, self.scan_poses[..., :3]-state[..., None, :3])/distance_scale
        old = self.scan_poses[..., 3:7]
        qw = inv[..., :1]*old[..., :1]-(inv[..., 1:]*old[..., 1:]).sum(-1, keepdim=True)
        qv = inv[..., :1]*old[..., 1:]+old[..., :1]*inv[..., 1:]+torch.cross(inv[..., 1:].expand_as(old[..., 1:]),old[..., 1:],dim=-1)
        relative = torch.cat((qw,qv),-1)
        relative = torch.where(relative[..., :1]<0, -relative, relative)
        age = (now[:,None]-self.scan_times).clamp_min(0).clamp_max(5.)
        age = age[:,None,:,None].expand(*delta.shape[:-1],1)
        valid = self.scan_available[:,None].expand(*delta.shape[:-1])
        features = torch.cat((age,delta.clamp(-1,1),relative),-1)
        return features.masked_fill(~valid[...,None],0.), valid.clone()


class RollingMid360:
    backend = 'warp_mid360_rolling_v1'

    def __init__(self, cfg, scene_size_xy, world_obstacles, world_origins, *,
                 agents_per_world, physics_dt, peer_dimensions_m, device, raycast=None):
        self.cfg, self.device = dict(cfg), torch.device(device)
        self.worlds, self.agents = len(world_obstacles), agents_per_world
        self.dt = float(physics_dt)
        self.ticks_per_scan = round(1/(cfg['scan_hz']*self.dt))
        if not math.isclose(self.ticks_per_scan*self.dt*cfg['scan_hz'], 1., abs_tol=1.e-8):
            raise ValueError('scan period must contain an integer number of physics ticks')
        self.points = round(cfg['point_rate_hz']/cfg['scan_hz'])
        self.point_time_offsets_s = torch.empty(self.points, device=self.device)
        for tick in range(self.ticks_per_scan):
            first, last = tick*self.points//self.ticks_per_scan, (tick+1)*self.points//self.ticks_per_scan
            fraction = (torch.arange(last-first, device=self.device)+.5)/(last-first)
            self.point_time_offsets_s[first:last] = (tick+fraction-self.ticks_per_scan)*self.dt
        self.origins = torch.tensor(world_origins, device=self.device, dtype=torch.float32)
        self.rotation = mount_rotation(cfg, device=self.device)
        self.mount = torch.tensor(cfg['mount_position_body_m'], device=self.device)
        self.peer_dimensions = peer_dimensions_m
        self.mesh = None
        if raycast is None:
            from .warp_raycast_runtime import make_mesh, first_hit_distances
            vertices, faces = combined_static_scene_mesh(scene_size_xy, world_obstacles, world_origins)
            self.mesh = make_mesh(vertices, faces, device=str(self.device))
            self._raycast = lambda starts, dirs, far: first_hit_distances(starts, dirs, self.mesh, far)
        else:
            self._raycast = raycast
        shape = (self.worlds, self.agents, self.points)
        self.starts = torch.zeros(*shape, 3, device=self.device)
        self.directions = torch.zeros_like(self.starts)
        self.ranges = torch.full(shape, torch.nan, device=self.device)
        self.map_ranges = torch.full_like(self.ranges, torch.nan)
        self.people = None  # Optional truth scene: used ONLY for ray intersections.
        self.point_cloud_local = torch.full_like(self.starts, torch.nan)
        stride = cfg['mapping_ray_stride']
        self.latest_starts = self.starts[:, :, ::stride].clone()
        self.latest_directions = self.latest_starts.clone()
        self.latest_ranges = self.map_ranges[:, :, ::stride].clone()
        w, h = cfg['actor_image_size']
        self.image = torch.ones(self.worlds, self.agents, h, w, device=self.device)
        self.valid = torch.zeros_like(self.image, dtype=torch.bool)
        self.frame_poses = torch.zeros(self.worlds, self.agents, 7, device=self.device)
        self.ticks = torch.zeros(self.worlds, dtype=torch.long, device=self.device)
        self.frame_ticks = torch.full_like(self.ticks, -1)
        self.fresh = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)

    def reset_indices(self, ids):
        ids = normalize_world_ids(ids, self.worlds)
        self.ticks[ids] = 0
        self.frame_ticks[ids] = -1
        self.fresh[ids] = False
        self.image[ids] = 1.
        self.valid[ids] = False
        self.frame_poses[ids] = 0.
        self.ranges[ids] = torch.nan
        self.map_ranges[ids] = torch.nan
        self.latest_ranges[ids] = torch.nan
        self.point_cloud_local[ids] = torch.nan
        self.starts[ids] = 0.
        self.directions[ids] = 0.
        self.latest_starts[ids] = 0.
        self.latest_directions[ids] = 0.

    def advance(self, before, after, alive=None):
        """Emit points during one physics interval, using interpolated poses."""
        phase = self.ticks.remainder(self.ticks_per_scan)
        for tick in phase.unique().tolist():
            ids = torch.nonzero(phase == tick).flatten()
            first = tick*self.points//self.ticks_per_scan
            last = (tick+1)*self.points//self.ticks_per_scan
            n = last-first
            index = torch.arange(first, last, device=self.device)
            sequence = (self.ticks[ids]//self.ticks_per_scan)[:, None]*self.points+index[None]
            rays = scan_directions(sequence, self.cfg) @ self.rotation.T
            blocked = self_blocked(rays, self.cfg)
            fraction = ((torch.arange(n, device=self.device)+.5)/n)[None, None, :, None]
            b, a = before[ids], after[ids]
            q0, q1 = b[..., 3:7], a[..., 3:7]
            q1 = torch.where((q0*q1).sum(-1, keepdim=True) < 0, -q1, q1)
            q = q0[:, :, None]*(1-fraction)+q1[:, :, None]*fraction
            pos = b[:, :, None, :3]*(1-fraction)+a[:, :, None, :3]*fraction
            starts = pos + rotate(q, self.mount)
            dirs = rotate(q, rays[:, None])
            static = self._raycast(starts, dirs, float(self.cfg['max_range_m']))
            # Other aircraft occlude rays but are not integrated as permanent map solids.
            peer = torch.full_like(static, torch.inf)
            for target in range(self.agents):
                rel = starts-pos[:, target:target+1]
                inv = q[:, target:target+1].clone()
                inv[..., 1:] *= -1
                dist = ray_box_distance(rotate(inv, rel), rotate(inv, dirs), [0., 0., 0.], self.peer_dimensions)
                dist[:, target] = torch.inf
                if alive is not None:
                    dist = dist.masked_fill(~alive[ids, target, None, None], torch.inf)
                peer = torch.minimum(peer, dist)
            environment = static
            if self.people is not None:
                times = (self.ticks[ids, None]+fraction[0, 0, :, 0])*self.dt
                human = self.people.raycast(starts-self.origins[ids, None, None], dirs, times, ids)
                environment = torch.minimum(static, human)
            nearest = torch.minimum(environment, peer)
            valid = torch.isfinite(nearest) & (nearest >= self.cfg['min_range_m']) & (nearest <= self.cfg['max_range_m'])
            valid &= ~blocked[:, None]
            if alive is not None:
                valid &= alive[ids, :, None]
            self.starts[ids, :, first:last] = starts-self.origins[ids, None, None]
            self.directions[ids, :, first:last] = dirs
            self.ranges[ids, :, first:last] = torch.where(valid, nearest, torch.nan)
            self.map_ranges[ids, :, first:last] = torch.where(valid & (environment <= peer), nearest, torch.nan)
        self.ticks += 1
        complete = self.ticks.remainder(self.ticks_per_scan) == 0
        ids = torch.nonzero(complete).flatten()
        if len(ids):
            if bool(self.fresh[ids].any()):
                raise RuntimeError('unconsumed lidar scan would be overwritten')
            # Reproject returns into the END-of-scan sensor frame (ideal deskew).
            q = after[ids, :, None, 3:7].clone()
            q[..., 1:] *= -1
            world_points = self.starts[ids] + self.directions[ids]*torch.nan_to_num(self.ranges[ids], nan=0.)[..., None]
            # Same acquired returns, no pedestrian identity/velocity labels.
            # Keep the existing peer-exclusion convention for static fusion.
            self.point_cloud_local[ids] = world_points.masked_fill(~torch.isfinite(self.map_ranges[ids])[..., None], torch.nan)
            delta = world_points-(after[ids, :, None, :3]-self.origins[ids, None, None])
            sensor_points = (rotate(q, delta)-self.mount) @ self.rotation
            img, mask = spherical_range_image(sensor_points, torch.isfinite(self.ranges[ids]), self.cfg)
            self.image[ids], self.valid[ids] = img, mask
            self.frame_poses[ids] = after[ids, :, :7]
            self.frame_poses[ids, :, :3] -= self.origins[ids, None]
            stride = self.cfg['mapping_ray_stride']
            self.latest_starts[ids] = self.starts[ids, :, ::stride]
            self.latest_directions[ids] = self.directions[ids, :, ::stride]
            self.latest_ranges[ids] = self.map_ranges[ids, :, ::stride]
            self.frame_ticks[ids] = self.ticks[ids]
            self.fresh[ids] = True

    def capture(self, world_mask=None):
        enabled = torch.ones_like(self.fresh) if world_mask is None else world_mask
        fresh = self.fresh & enabled
        # Age=one full scan until the first frame arrives; validity remains zero.
        age = torch.where(self.frame_ticks >= 0, (self.ticks-self.frame_ticks)*self.dt,
                          torch.full_like(self.ticks, self.ticks_per_scan)*self.dt)
        result = dict(range_image=self.image, valid_image=self.valid, fresh=fresh.clone(),
                      frame_pose_local=self.frame_poses, sensor_time_s=self.ticks*self.dt,
                      frame_age_s=age, frame_end_s=self.frame_ticks*self.dt,
                      point_time_offsets_s=self.point_time_offsets_s[::self.cfg['mapping_ray_stride']],
                      ray_starts_local=self.latest_starts, ray_directions=self.latest_directions,
                      ranges=self.latest_ranges, point_cloud_local=self.point_cloud_local, backend=self.backend)
        self.fresh[fresh] = False
        return result

    def close(self):
        self.mesh = None
