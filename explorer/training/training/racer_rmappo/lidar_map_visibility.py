"""Bounded, occlusion-aware ray scoring using ONLY the observed voxel map.

Each ray stops at its first unknown/occupied/outside sample. Unknown behind
that sample cannot contribute. This is an expected frontier score, not a
claim that unobserved space is free or that a future scan will hit a surface.
"""
from __future__ import annotations

import torch

from .mid360_sensor import angular_grid, self_blocked, rotate


def unique_key_count(keys):
    ordered = keys.sort(-1).values
    different = torch.cat((torch.ones_like(ordered[..., :1], dtype=torch.bool),
                           ordered[..., 1:] != ordered[..., :-1]), -1)
    return ((ordered >= 0) & different).sum(-1)


class LidarMapVisibility:
    def __init__(self, mapper, settings):
        self.mapper, self.settings = mapper, dict(settings)
        cfg = mapper.camera
        rays = angular_grid(cfg, settings['rays_vertical'], settings['rays_horizontal'], device=mapper.device).reshape(-1, 3)
        self.rays = rays[~self_blocked(rays, cfg)]
        if not len(self.rays):
            raise ValueError('visibility scoring has no unoccluded lidar rays')
        self.mount = torch.tensor(cfg['mount_position_body_m'], device=mapper.device)
        self.distances = torch.arange(cfg['min_range_m'], cfg['max_range_m']+1.e-6,
                                      settings['ray_step_m'], device=mapper.device)
        self.pose_batch_size = int(settings['pose_batch_size'])

    @torch.no_grad()
    def first_unknown_keys(self, positions, quaternions, worlds):
        """Return [pose,ray] first-unseen voxel ids, or -1 for blocked rays.

        Sample spacing is at most half a voxel. Ray marching is a discretized
        scoring approximation; map integration remains a separate operation.
        """
        if positions.ndim != 2 or positions.shape[-1] != 3 or quaternions.shape != (len(positions),4) or worlds.shape != (len(positions),):
            raise ValueError('visibility expects flattened positions/quaternions/world ids')
        result = torch.full((len(positions), len(self.rays)), -1, device=positions.device, dtype=torch.long)
        mapper = self.mapper
        for start in range(0, len(positions), self.pose_batch_size):
            end = min(start+self.pose_batch_size,len(positions))
            q = quaternions[start:end, None]
            direction = rotate(q, self.rays[None])
            origin = positions[start:end]+rotate(quaternions[start:end],self.mount)
            points = origin[:,None,None]+direction[:,:,None]*self.distances[None,None,:,None]
            index,inside = mapper._linear_cells(points)
            safe_index = index.clamp(0,mapper.volume-1)
            w = worlds[start:end,None,None]
            state = mapper.state.flatten(1)[w,safe_index]
            free = inside & (state == 0)
            prefix = torch.cat((torch.ones_like(free[...,:1]),free.cumprod(-1).bool()[...,:-1]),-1)
            unseen = ~mapper.seen_free_voxels.flatten(1)[w,safe_index]
            visible = prefix & inside & (state == -1) & unseen
            # Only the first non-free sample can be counted, never the volume
            # behind unknown or occupied space, and never a clipped boundary.
            result[start:end] = torch.where(visible,safe_index,-1).amax(-1)
        return result

    def fraction(self, positions, quaternions, worlds):
        keys = self.first_unknown_keys(positions,quaternions,worlds)
        return unique_key_count(keys).float()/len(self.rays)
