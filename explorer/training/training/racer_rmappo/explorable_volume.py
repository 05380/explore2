"""Privileged volume reference for scoring only; never an actor/map input.

Reference = voxel-centre free space, 6-connected to the launch seed. Solid
interiors and sealed air pockets are excluded, without obstacle inflation or
shrinking the height range. Boxes and 16-sided cylinders match raycast meshes.
"""
from __future__ import annotations

import math
import numpy as np
import torch

METRIC = 'explorable_free_volume_v1'


def volume_feature_transfer(saved, current, *, allow_transfer=False):
    old = saved.get('observation', {}).get('coverage_feature_version', 'legacy_v1')
    new = current.get('observation', {}).get('coverage_feature_version', 'legacy_v1')
    if old == new:
        return False
    old_obs, new_obs = dict(saved['observation']), dict(current['observation'])
    old_obs.pop('coverage_feature_version', None); new_obs.pop('coverage_feature_version', None)
    if (not allow_transfer or new != 'observed_voxel_volume_v1' or old_obs != new_obs or
            current['mapping'].get('evaluation_coverage_metric') != METRIC):
        raise ValueError('coverage observation semantics differ; explicit --allow-volume-transfer required')
    return True


def launch_connected_free(free, seed_zyx):
    """Exact 6-connectivity via row runs, avoiding a Python loop per voxel."""
    free = np.asarray(free, dtype=bool)
    if free.ndim != 3 or not free[tuple(seed_zyx)]:
        raise ValueError('launch seed must lie in reference free space')
    parents, runs, rows = [], [], {}
    seed_node = None

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[b] = a

    for z in range(free.shape[0]):
        for y in range(free.shape[1]):
            edge = np.diff(np.r_[False, free[z, y], False].astype(np.int8))
            starts, ends = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
            current = []
            for start, end in zip(starts.tolist(), ends.tolist()):
                node = len(parents)
                parents.append(node)
                runs.append((z, y, start, end))
                current.append((start, end, node))
                if z == seed_zyx[0] and y == seed_zyx[1] and start <= seed_zyx[2] < end:
                    seed_node = node
            for neighbor in (rows.get((z, y-1), []), rows.get((z-1, y), [])):
                i = j = 0
                while i < len(current) and j < len(neighbor):
                    a, b = current[i], neighbor[j]
                    if max(a[0], b[0]) < min(a[1], b[1]):
                        union(a[2], b[2])
                    if a[1] <= b[1]:
                        i += 1
                    else:
                        j += 1
            rows[z, y] = current
    root = find(seed_node)
    result = np.zeros_like(free)
    for node, (z, y, start, end) in enumerate(runs):
        if find(node) == root:
            result[z, y, start:end] = True
    return result


def solid_voxels(layout, shape_zyx, origin_xyz, resolution, *, cylinder_segments=16):
    """Voxel-centre membership in the exact static depth-mesh solids."""
    shape_xyz = np.asarray(shape_zyx[::-1])
    origin = np.asarray(origin_xyz)
    solid = np.zeros(shape_zyx, dtype=bool)
    for obstacle in layout:
        center, size = np.asarray(obstacle['position_m']), np.asarray(obstacle['size_m'])
        yaw = float(obstacle.get('yaw_rad', 0.))
        c, s = math.cos(yaw), math.sin(yaw)
        kind = obstacle.get('shape', 'box')
        if kind == 'box':
            extent = np.array([abs(c)*size[0]+abs(s)*size[1], abs(s)*size[0]+abs(c)*size[1], size[2]]) / 2
        elif kind == 'cylinder':
            extent = np.array([max(size[:2]), max(size[:2]), size[2]]) / 2
        else:
            raise ValueError(f'unsupported volume-reference solid: {kind}')
        lo = np.maximum(0, np.floor((center-extent-origin)/resolution).astype(int))
        hi = np.minimum(shape_xyz, np.ceil((center+extent-origin)/resolution).astype(int))
        if np.any(lo >= hi):
            continue
        x, y, z = [origin[i]+(np.arange(lo[i], hi[i])+.5)*resolution-center[i] for i in range(3)]
        yy, xx = np.meshgrid(y, x, indexing='ij')
        if kind == 'box':
            inside_xy = (np.abs(c*xx+s*yy) <= size[0]/2) & (np.abs(-s*xx+c*yy) <= size[1]/2)
        else:
            angles = np.arange(cylinder_segments)*2*np.pi/cylinder_segments+yaw
            vertices = np.stack((size[0]/2*np.cos(angles), size[1]/2*np.sin(angles)), -1)
            inside_xy = np.ones(xx.shape, dtype=bool)
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
                inside_xy &= (b[0]-a[0])*(yy-a[1])-(b[1]-a[1])*(xx-a[0]) >= -1e-7
        solid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] |= (np.abs(z) <= size[2]/2)[:,None,None] & inside_xy
    return solid


class ExplorableVolumeReference:
    """One immutable launch-connected physical free mask per scene layout."""
    def __init__(self, mapper, layouts, *, launch_xyz=(0.,0.,1.5)):
        self.resolution, self.shape = mapper.resolution, mapper.shape_zyx
        self.voxel_m3 = self.resolution ** 3
        origin = mapper.origin_xyz.detach().cpu().numpy()
        seed_xyz = np.floor((np.asarray(launch_xyz)-origin)/self.resolution).astype(int)
        masks, solids, counts = [], [], []
        for layout in layouts:
            solid = solid_voxels(layout, self.shape, origin, self.resolution)
            free = ~solid
            connected = launch_connected_free(free, tuple(seed_xyz[::-1]))
            masks.append(connected); solids.append(solid)
            counts.append(dict(solid_voxels=int(solid.sum()), physical_free_voxels=int(free.sum()),
                               excluded_disconnected_free_voxels=int((free & ~connected).sum()),
                               explorable_free_voxels=int(connected.sum())))
        self.mask = torch.as_tensor(np.stack(masks), device=mapper.device)
        self.solid = torch.as_tensor(np.stack(solids), device=mapper.device)
        self.ids = mapper.region_ids[0].long()
        self.regions = mapper.num_regions
        self.total = self.mask.sum((1,2,3))
        self.region_totals = torch.stack([
            (self.mask & (self.ids == r)[None,None]).sum((1,2,3)) for r in range(self.regions)], -1)
        if bool((self.total == 0).any()) or bool((self.region_totals == 0).any()):
            raise ValueError('reference contains an empty explorable region')
        self.counts = counts

    def measure(self, observed_state):
        correct_free = (observed_state == 0) & self.mask
        known = correct_free.sum((1,2,3))
        regional = torch.stack([(correct_free & (self.ids == r)[None,None]).sum((1,2,3))
                                for r in range(self.regions)], -1)
        by_height_count = correct_free.sum((2,3))
        return dict(coverage=known / self.total, region_coverage=regional / self.region_totals,
                    observed_free_volume_m3=known * self.voxel_m3,
                    explorable_volume_m3=self.total * self.voxel_m3,
                    coverage_by_height=by_height_count / self.mask.sum((2,3)).clamp_min(1),
                    false_free_fraction=((observed_state == 0) & self.solid).sum((1,2,3)) /
                                        (observed_state == 0).sum((1,2,3)).clamp_min(1))

    def report(self):
        return dict(metric=METRIC, resolution_m=self.resolution, shape_zyx=list(self.shape),
                    definition='Correctly observed FREE voxel centres / static launch-connected physical free voxel centres.',
                    excludes=['solid interiors', 'sealed free components not connected to launch'],
                    obstacle_inflation_for_denominator=False, reference_geometry_actor_input=False,
                    region_explorable_volume_m3=(self.region_totals*self.voxel_m3).cpu().tolist(),
                    worlds=[dict(**row, explorable_volume_m3=row['explorable_free_voxels']*self.voxel_m3,
                                 excluded_solid_volume_m3=row['solid_voxels']*self.voxel_m3)
                            for row in self.counts])
