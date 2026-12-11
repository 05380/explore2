"""Low-frequency routing references through observed free space.

GPU callers provide one small, already inflated horizontal safety slice. This
bounded CPU graph search chooses a reference, never a velocity or flight path
for the controller. Scene geometry and ground-truth coverage are not inputs.
"""
from collections import deque

import numpy as np


def transfer_reference(safe, heat, region_ids, position, *, origin, resolution,
                       region, lower, upper, stride_m=1., lookahead_m=5.,
                       minimum_range_m=12., destination=None, failures=(), failure_radius_m=4.,
                       return_details=False, target_exclusions=()):
    safe = np.asarray(safe, dtype=bool)
    height, width = safe.shape
    stride = max(1, round(stride_m / resolution))
    ys, xs = np.arange(0, height, stride), np.arange(0, width, stride)
    iy, ix = np.meshgrid(ys, xs, indexing='ij')
    xy = np.stack((origin[0] + (ix + .5) * resolution,
                   origin[1] + (iy + .5) * resolution), -1)
    nodes = safe[iy, ix] & ((xy >= lower[:2]) & (xy <= upper[:2])).all(-1)
    ny, nx = nodes.shape
    if not nodes.any():
        return None

    def line_free(a, b):
        count = max(2, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / (resolution * .5))) + 1)
        points = a[None, :2] + np.linspace(0., 1., count)[:, None] * (b[:2] - a[:2])
        cells = np.floor((points - origin[:2]) / resolution).astype(int)
        inside = ((cells >= 0) & (cells < [width, height])).all(-1)
        # The measured vehicle occupies its current cell, even if the forward
        # camera has not labelled that single cell. No unknown corridor is added.
        own_cell = np.all(cells == np.floor((a[:2] - origin[:2]) / resolution).astype(int), -1)
        good = inside & (safe[cells[:, 1].clip(0, height-1), cells[:, 0].clip(0, width-1)] | own_cell)
        return bool(good.all())

    delta = np.linalg.norm(xy - position[:2], axis=-1)
    starts = np.flatnonzero(nodes & (delta <= 4.))
    starts = starts[np.argsort(delta.flat[starts])][:24]
    start = None
    for index in starts:
        point = np.r_[xy.reshape(-1, 2)[index], position[2]]
        if line_free(position, point):
            start = int(index)
            break
    if start is None:
        return None

    directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    edges = []
    yy, xx = np.indices(nodes.shape)
    for dy, dx in directions:
        ty, tx = yy + dy, xx + dx
        inside = (ty >= 0) & (ty < ny) & (tx >= 0) & (tx < nx)
        permitted = nodes & inside & nodes[ty.clip(0, ny-1), tx.clip(0, nx-1)]
        # Every intermediate fine cell is free; diagonal edges cannot cut corners.
        for k in range(1, stride):
            permitted &= safe[(iy + dy*k).clip(0, height-1), (ix + dx*k).clip(0, width-1)]
        if dx and dy:
            permitted &= nodes[yy, tx.clip(0, nx-1)] & nodes[ty.clip(0, ny-1), xx]
        edges.append(permitted.reshape(-1))
    parent = np.full(nodes.size, -1, dtype=np.int32)
    distance = np.full(nodes.size, -1, dtype=np.int32)
    distance[start] = 0
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for edge, (dy, dx) in zip(edges, directions):
            if not edge[current]:
                continue
            neighbor = current + dy*nx + dx
            if distance[neighbor] >= 0:
                continue
            parent[neighbor] = current
            distance[neighbor] = distance[current] + 1
            queue.append(neighbor)

    reachable = distance.reshape(nodes.shape) >= 0
    route_cost=1.+np.maximum(distance.reshape(nodes.shape),0)*stride_m
    target_ok = reachable & (delta >= 2.)
    if region is not None:target_ok &= region_ids[iy, ix] == region
    for center in failures:
        target_ok &= np.linalg.norm(xy - np.asarray(center)[:2], axis=-1) >= failure_radius_m
    for center,radius in target_exclusions:
        target_ok &= np.linalg.norm(xy - np.asarray(center)[:2], axis=-1) >= radius
    novelty = heat[iy, ix]
    target_ok &= novelty > 0
    target = None
    if destination is not None:
        near_destination = np.linalg.norm(xy - destination[:2], axis=-1)
        choices = np.flatnonzero(target_ok & (near_destination <= 3.))
        if len(choices):
            target = int(choices[np.argmin(near_destination.flat[choices])])
    kind = 2
    if target is None:
        far = target_ok & (delta >= minimum_range_m)
        choices = far if far.any() else target_ok
        if choices.any():
            score = np.where(choices, novelty / route_cost, -1.)
            target = int(np.argmax(score))
        else:
            # A border with no local views still needs an inward motion reference.
            margin = np.minimum(xy-lower[:2], upper[:2]-xy).min(-1)
            current_margin = np.minimum(position[:2]-lower[:2], upper[:2]-position[:2]).min()
            choices = reachable & (delta >= 2.) & (margin >= max(2., current_margin + 1.))
            if not choices.any():
                return None
            score = np.where(choices, margin / route_cost, -1.)
            target = int(np.argmax(score))
            kind = 3
    path = [target]
    while path[-1] != start:
        path.append(int(parent[path[-1]]))
    path.reverse()
    flat_xy = xy.reshape(-1, 2)
    waypoint = None
    for index in path:
        point = np.r_[flat_xy[index], position[2]]
        if np.linalg.norm(point[:2]-position[:2]) > lookahead_m:
            break
        if line_free(position, point):
            waypoint = point
        elif waypoint is not None:
            break
    if waypoint is None or np.linalg.norm(waypoint[:2]-position[:2]) < .75:
        return None
    goal = np.r_[flat_xy[target], position[2]]
    if return_details:
        route_xy = flat_xy[np.asarray(path)]
        remaining = float(np.linalg.norm(route_xy[0] - position[:2]) +
                          np.linalg.norm(np.diff(route_xy, axis=0), axis=-1).sum())
        return waypoint, goal, kind, dict(remaining_route_m=remaining)
    return waypoint, goal, kind
