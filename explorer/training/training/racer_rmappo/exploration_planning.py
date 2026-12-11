"""Conservative paths and frozen candidate actions, independent of Isaac/PPO.

This is NOT the RACER B-spline optimizer. It supplies geometric input to that
backend and a clearly identified low-speed diagnostic path follower.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import heapq
import itertools
import math
from typing import Protocol
import numpy as np

from .exploration_mapping import FREE, UNKNOWN, MapSnapshot, ray_cells

NEIGHBORS = ((1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1))


@lru_cache(maxsize=64)
def clearance_offsets(resolution: float, clearance_m: float, mode="cube"):
    """Blocking voxel offsets for a certificate over the ENTIRE query voxel.

    Two axis-aligned voxels at index displacement d have minimum box distance
    resolution * ||max(abs(d)-1, 0)||. If that distance is below the requested
    clearance, the neighbor must be free. This is not a center-point distance.
    Face-neighbor center segments lie inside the union of their two safe boxes;
    arbitrary splines still need an independent continuous certificate.
    """
    if (not math.isfinite(clearance_m) or clearance_m < 0 or
            not math.isfinite(resolution) or resolution <= 0):
        raise ValueError("invalid clearance/resolution")
    if mode not in ("cube", "whole_voxel_euclidean"):
        raise ValueError("unknown clearance mode")
    radius = int(math.ceil(clearance_m/resolution))
    offsets = itertools.product(range(-radius, radius+1), repeat=3)
    return tuple(d for d in offsets if mode=="cube" or d==(0,0,0) or
        math.sqrt(sum(max(abs(x)-1,0)**2 for x in d))*resolution < clearance_m)


def clearance_mask(snapshot: MapSnapshot, clearance_m: float, bounds=None, mode="cube"):
    """Conservative whole-voxel inflation of occupied, unknown and map exterior.

    cube preserves the historical default; whole_voxel_euclidean removes only
    unnecessary box corners. Both certify all positions in each marked voxel.
    Optional flight bounds constrain centers (body clearance is separate).
    """
    offsets = clearance_offsets(snapshot.spec.resolution, clearance_m, mode)
    radius = int(math.ceil(clearance_m/snapshot.spec.resolution))
    free = snapshot.state == FREE
    padded = np.pad(free, radius, constant_values=False)
    safe = np.ones_like(free)
    for delta in offsets:
        safe &= padded[tuple(slice(d+radius, d+radius+n) for d,n in zip(delta, free.shape))]
    if bounds is not None:
        for axis in range(3):
            centers = snapshot.spec.origin[axis] + (np.arange(free.shape[axis])+.5)*snapshot.spec.resolution
            axis_shape = [1, 1, 1]
            axis_shape[axis] = free.shape[axis]
            safe &= ((centers >= bounds[0][axis]) & (centers <= bounds[1][axis])).reshape(axis_shape)
    return safe


@dataclass(frozen=True)
class Route:
    status: str
    map_revision: int
    points: tuple[tuple[float, float, float], ...] = ()
    length_m: float = 0.
    expanded: int = 0


@dataclass(frozen=True)
class PlanningWorkspace:
    """Reusable geometry for one immutable map observation.

    Candidate families used to rebuild the same clearance mask and connected
    component independently.  The identity fields make accidental reuse after
    map fusion or reset a hard error instead of a stale-planning shortcut.
    """
    episode_id: str
    map_revision: int
    start_m: tuple[float, float, float]
    safe: np.ndarray
    parents: dict
    distances: dict


def build_planning_workspace(snapshot, start, clearance_m=.5, bounds=None,
                             clearance_mode="cube", continuous_start_recovery=False,
                             safe=None):
    start = tuple(float(value) for value in start)
    if safe is None:
        safe = clearance_mask(snapshot, clearance_m, bounds, mode=clearance_mode)
    else:
        safe = np.asarray(safe)
        if safe.dtype != bool or safe.shape != snapshot.spec.shape:
            raise ValueError("precomputed safe mask does not match map")
        # Own the array so an external tensor/view cannot mutate the planning
        # certificate while the candidate batch is frozen.
        safe = safe.copy()
    parents, distances = _reachable(snapshot, safe, start,
        start_clearance_m=clearance_m if continuous_start_recovery else None, bounds=bounds)
    safe.setflags(write=False)
    return PlanningWorkspace(snapshot.episode_id, snapshot.revision, start, safe, parents, distances)


def validate_planning_workspace(workspace, snapshot, start):
    if not isinstance(workspace, PlanningWorkspace):
        raise ValueError("planning workspace required")
    if (workspace.episode_id != snapshot.episode_id or workspace.map_revision != snapshot.revision
            or not np.allclose(workspace.start_m, start, rtol=0., atol=1e-9)
            or workspace.safe.shape != snapshot.spec.shape):
        raise ValueError("stale planning workspace")
    return workspace


def _segment_box_distances(start, end, lower, upper):
    """Exact minimum segment-to-AABB distances (piecewise quadratic in t).

    Break at every box-face crossing, then minimize on each interval. Unlike
    point sampling this detects a thin blocked box between safe endpoints.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if not len(lower):
        return np.empty(0)
    direction = end-start
    crossings = np.divide(np.concatenate((lower-start, upper-start), axis=1),
        np.tile(direction, 2), out=np.zeros((len(lower), 6)), where=np.tile(direction != 0, 2))
    edges = np.sort(np.c_[np.zeros(len(lower)), np.clip(crossings, 0., 1.), np.ones(len(lower))], axis=1)
    left, right = edges[:, :-1], edges[:, 1:]
    midpoints = start + ((left+right)/2)[..., None]*direction
    bound = np.maximum(lower[:, None], np.minimum(midpoints, upper[:, None]))
    outside = (midpoints < lower[:, None]) | (midpoints > upper[:, None])
    slope = np.where(outside, direction, 0.)
    offset = np.where(outside, start-bound, 0.)
    quadratic = np.sum(slope*slope, axis=-1)
    optimum = np.divide(-np.sum(offset*slope, axis=-1), quadratic,
        out=left.copy(), where=quadratic > 0)
    times = np.maximum(left, np.minimum(optimum, right))
    points = start + times[..., None]*direction
    gaps = np.maximum(np.maximum(lower[:, None]-points, points-upper[:, None]), 0.)
    return np.sqrt(np.min(np.sum(gaps*gaps, axis=-1), axis=1))


def _certified_start_segment(snapshot, start, end, clearance_m, bounds=None):
    """Continuous connector certificate; unknown and map exterior stay blocked."""
    spec = snapshot.spec
    points = np.asarray((start, end), dtype=float)
    if points.shape != (2, 3) or not np.isfinite(points).all():
        return False
    if bounds is not None and (np.any(points < bounds[0]) or np.any(points > bounds[1])):
        return False
    required = clearance_m+1e-9  # Conservative numerical margin, never a relaxation.
    if min(np.min(points-spec.origin), np.min(spec.upper-points)) < required:
        return False
    lo = np.maximum(np.floor((points.min(axis=0)-required-spec.origin)/spec.resolution).astype(int), 0)
    hi = np.minimum(np.floor((points.max(axis=0)+required-spec.origin)/spec.resolution).astype(int)+1, spec.shape)
    indices = np.argwhere(snapshot.state[tuple(slice(a,b) for a,b in zip(lo,hi))] != FREE)+lo
    lower = np.asarray(spec.origin)+indices*spec.resolution
    distances = _segment_box_distances(points[0], points[1], lower, lower+spec.resolution)
    return bool(np.all(distances >= required))


def routing_start(snapshot, safe, start, *, start_clearance_m=None, bounds=None):
    """Connect an actual position to ONE nearby whole-voxel-safe graph root.

    None preserves strict historical behavior. Recovery checks at most the 26
    neighboring cells, within sqrt(3)*resolution, in distance/index order. It
    never changes occupancy, moves the body, or selects an exploration target.
    The resulting spline still needs its independent continuous certificate.
    """
    if start_clearance_m is not None and (not math.isfinite(start_clearance_m) or start_clearance_m <= 0):
        raise ValueError('start connector clearance must be positive and finite')
    spec = snapshot.spec
    position = np.asarray(start, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        return None
    first = spec.index(position)
    if not spec.contains(first):
        return None
    if start_clearance_m is not None and bounds is not None and (np.any(position < bounds[0]) or np.any(position > bounds[1])):
        return None
    if safe[first]:
        return first
    if start_clearance_m is None:
        return None
    choices = []
    for delta in itertools.product((-1, 0, 1), repeat=3):
        cell = tuple(a+b for a,b in zip(first, delta))
        if spec.contains(cell) and safe[cell]:
            distance = math.dist(position, spec.center(cell))
            if distance <= math.sqrt(3)*spec.resolution:
                choices.append((distance, cell))
    for _, cell in sorted(choices):
        if _certified_start_segment(snapshot, position, spec.center(cell), start_clearance_m, bounds):
            return cell
    return None


def astar(snapshot: MapSnapshot, start, goal, clearance_m=.5, bounds=None,
          max_expansions=100000, safe=None, clearance_mode="cube", continuous_start_recovery=False):
    safe = clearance_mask(snapshot, clearance_m, bounds, mode=clearance_mode) if safe is None else safe
    spec = snapshot.spec
    first = routing_start(snapshot, safe, start,
        start_clearance_m=clearance_m if continuous_start_recovery else None, bounds=bounds)
    last = spec.index(goal)
    if first is None or not spec.contains(last) or not safe[last]:
        return Route("UNSAFE_ENDPOINT", snapshot.revision)
    parent, costs = {first: None}, {first: 0.}
    frontier = [(math.dist(first, last), 0., first)]
    expanded = 0
    while frontier and expanded < max_expansions:
        _, cost, node = heapq.heappop(frontier)
        if cost > costs[node]:
            continue
        expanded += 1
        if node == last:
            indices = []
            while node is not None:
                indices.append(node)
                node = parent[node]
            points = [tuple(float(x) for x in start)]
            points.extend(tuple(spec.center(i)) for i in reversed(indices))
            points.append(tuple(float(x) for x in goal))
            points = tuple(p for i, p in enumerate(points) if i == 0 or math.dist(p, points[i-1]) > 1e-9)
            length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
            return Route("OK", snapshot.revision, points, length, expanded)
        for delta in NEIGHBORS:
            nxt = tuple(a+b for a, b in zip(node, delta))
            if spec.contains(nxt) and safe[nxt] and cost+1 < costs.get(nxt, math.inf):
                parent[nxt], costs[nxt] = node, cost+1
                heapq.heappush(frontier, (cost+1+math.dist(nxt, last), cost+1, nxt))
    return Route("SEARCH_LIMIT" if frontier else "NO_PATH", snapshot.revision, expanded=expanded)


@dataclass(frozen=True)
class ObservationPose:
    candidate_id: str
    position_m: tuple[float, float, float]
    yaw_rad: float
    path_length_m: float
    source: str
    frontier_index: tuple[int, int, int]


@dataclass(frozen=True)
class CandidateBatch:
    batch_id: str
    episode_id: str
    map_revision: int
    slots: tuple[ObservationPose | None, ...]
    continue_valid: bool

    @property
    def action_mask(self):
        return tuple(p is not None for p in self.slots) + (self.continue_valid, True)

    @property
    def continue_index(self):
        return len(self.slots)

    @property
    def wait_index(self):
        return len(self.slots)+1

    def resolve(self, index: int, batch_id: str):
        if batch_id != self.batch_id:
            raise ValueError("stale candidate batch: never reinterpret old slot indices")
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.action_mask) or not self.action_mask[index]:
            raise ValueError("invalid or masked action")
        if index == self.continue_index:
            return "CONTINUE"
        if index == self.wait_index:
            return "WAIT"
        return self.slots[index]


def _reachable(snapshot, safe, start, *, start_clearance_m=None, bounds=None):
    """Six-connected routing graph; also used to retain distant frontier gateways."""
    from collections import deque
    first = routing_start(snapshot, safe, start, start_clearance_m=start_clearance_m, bounds=bounds)
    if first is None:
        return {}, {}
    parents, distances, queue = {first: None}, {first: math.dist(start, snapshot.spec.center(first))}, deque([first])
    while queue:
        node = queue.popleft()
        for delta in NEIGHBORS:
            nxt = tuple(a+b for a, b in zip(node, delta))
            if snapshot.spec.contains(nxt) and safe[nxt] and nxt not in parents:
                parents[nxt] = node
                distances[nxt] = distances[node]+snapshot.spec.resolution
                queue.append(nxt)
    return parents, distances


@lru_cache(maxsize=64)
def _camera_basis(forward_values, up_values, mount_values):
    forward=np.asarray(forward_values,dtype=float);up=np.asarray(up_values,dtype=float)
    mount=np.asarray(mount_values,dtype=float)
    if (forward.shape!=(3,) or up.shape!=(3,) or mount.shape!=(3,)
            or not np.isfinite([forward,up,mount]).all()
            or min(np.linalg.norm(forward),np.linalg.norm(up))<1e-8):
        raise ValueError('invalid camera axes/mount')
    forward=forward/np.linalg.norm(forward);up=up/np.linalg.norm(up)
    if abs(np.dot(forward,up))>1e-5:raise ValueError('camera axes must be orthogonal')
    for value in (forward,up,mount):value.setflags(write=False)
    right=np.cross(forward,up);right.setflags(write=False)
    return forward,up,right,mount


def _camera_geometry(camera):
    return _camera_basis(tuple(camera['forward_axis_body']),tuple(camera['up_axis_body']),
        tuple(camera['mount_position_body_m']))


def frontier_in_camera_view(position, yaw, frontier_position, camera):
    """Level-body target pose, fixed calibrated camera; no hidden-world query."""
    dx, dy, dz = np.asarray(frontier_position)-position
    c, s = math.cos(yaw), math.sin(yaw)
    forward,up,right,mount=_camera_geometry(camera)
    body_delta = np.array([c*dx+s*dy, -s*dx+c*dy, dz])-mount
    axial = float(np.dot(body_delta, forward))
    if not camera["min_depth_m"] <= axial <= camera["max_depth_m"]:
        return False
    u = camera["cx"]+camera["fx"]*float(np.dot(body_delta,right))/axial
    v = camera["cy"]-camera["fy"]*float(np.dot(body_delta,up))/axial
    return 0 <= u < camera["width"] and 0 <= v < camera["height"]


def generate_candidates(snapshot, start, drone_id="drone_0", batch_sequence=0,
                        slots=64, clearance_m=.5, bounds=None, local_route_m=8.,
                        standoff_m=1.5, continue_valid=False, camera=None, clearance_mode="cube",
                        continuous_start_recovery=False, workspace=None, frontier_mask=None):
    if slots not in (32, 64) or local_route_m <= 0 or standoff_m <= 0:
        raise ValueError("use 32/64 slots and positive distances")
    if camera is None:
        raise ValueError("calibrated camera required for observation poses")
    spec = snapshot.spec
    if workspace is None:
        workspace = build_planning_workspace(snapshot, start, clearance_m, bounds,
            clearance_mode, continuous_start_recovery)
    else:
        validate_planning_workspace(workspace, snapshot, start)
    safe, parents, distances = workspace.safe, workspace.parents, workspace.distances
    poses = {}
    reachable = np.zeros(spec.shape, dtype=bool)
    if parents:
        reachable[tuple(np.array(list(parents), dtype=int).T)] = True
    if frontier_mask is None:
        unknown = snapshot.state == UNKNOWN
        # Frontier includes only in-map unknown neighbours, not map exterior.
        frontier = np.zeros(spec.shape, dtype=bool)
        for axis in range(3):
            a, b = [slice(None)]*3, [slice(None)]*3
            a[axis], b[axis] = slice(1, None), slice(None, -1)
            frontier[tuple(a)] |= unknown[tuple(b)]
            frontier[tuple(b)] |= unknown[tuple(a)]
        frontier &= snapshot.state == FREE
    else:
        frontier = np.asarray(frontier_mask)
        if frontier.dtype != bool or frontier.shape != spec.shape:
            raise ValueError("precomputed frontier mask does not match map")
    radius = int(math.ceil(standoff_m/spec.resolution))
    offsets = sorted(itertools.product(range(-radius, radius+1), repeat=3),
                     key=lambda p: (sum(v*v for v in p), p))
    # Compute the spherical stencil once, then filter all membership queries
    # in NumPy. Preserve the original distance/lexicographic traversal order.
    offsets = np.array([p for p in offsets if math.sqrt(sum(v*v for v in p))*spec.resolution
                        <= standoff_m+1e-9], dtype=int)
    shape = np.array(spec.shape)
    for raw in np.argwhere(frontier):
        f = tuple(int(i) for i in raw)
        viewpoint = None
        nearby = offsets+raw
        nearby = nearby[np.all((nearby >= 0) & (nearby < shape), axis=1)]
        nearby = nearby[reachable[tuple(nearby.T)]]
        for candidate_point in nearby:
            point = tuple(int(x) for x in candidate_point)
            if point in parents:
                direction = spec.center(f)-spec.center(point)
                if np.linalg.norm(direction[:2]) < 1e-6:
                    continue
                camera_heading = math.atan2(camera["forward_axis_body"][1], camera["forward_axis_body"][0])
                heading = math.atan2(direction[1], direction[0])-camera_heading
                test_yaw = round(heading/(math.pi/8))*(math.pi/8)
                if not frontier_in_camera_view(spec.center(point),test_yaw,spec.center(f),camera):
                    continue
                # A candidate must see its frontier through already-free cells.
                if all(snapshot.state[i] == FREE for i in ray_cells(spec, spec.center(point), spec.center(f))):
                    viewpoint = point
                    break
        if viewpoint is None:
            continue
        original = viewpoint
        while distances[viewpoint] > local_route_m and parents[viewpoint] is not None:
            viewpoint = parents[viewpoint]
        source = "frontier_view" if viewpoint == original else "route_node"
        target_direction = spec.center(f)-spec.center(viewpoint)
        if np.linalg.norm(target_direction[:2]) < 1e-6:
            # An upright fixed camera cannot inspect a purely vertical frontier
            # simply by changing yaw. Such poses await a 3D sensor-aware extension.
            continue
        yaw_bin = int(round((math.atan2(target_direction[1], target_direction[0])-camera_heading)/(math.pi/8))) % 16
        yaw = (yaw_bin*math.pi/8 + math.pi) % (2*math.pi)-math.pi
        key = (*viewpoint, yaw_bin)
        if key not in poses:
            cid = "v_" + "_".join(str(i) for i in key)
            poses[key] = ObservationPose(cid, tuple(spec.center(viewpoint)), yaw,
                                         distances[viewpoint], source, f)
    # Geometry-only farthest-point subsampling preserves heading/space diversity.
    pool = [poses[k] for k in sorted(poses)]
    selected = []
    if pool:
        vectors = np.array([(*p.position_m, math.cos(p.yaw_rad), math.sin(p.yaw_rad)) for p in pool])
        minimum = np.full(len(pool), np.inf)
        index = 0
        for _ in range(min(slots, len(pool))):
            selected.append(pool[index])
            minimum = np.minimum(minimum, np.sum((vectors-vectors[index])**2, axis=1))
            minimum[index] = -1.
            index = int(np.argmax(minimum))
    batch_id = f"{snapshot.episode_id}:{drone_id}:{snapshot.revision}:{batch_sequence}"
    return CandidateBatch(batch_id, snapshot.episode_id, snapshot.revision,
                          tuple(selected+[None]*(slots-len(selected))), bool(continue_valid))


@dataclass(frozen=True)
class GoalRequest:
    episode_id: str
    drone_id: str
    request_id: str
    candidate_batch_id: str
    map_revision: int
    pose: ObservationPose
    time_s: float


@dataclass(frozen=True)
class TrajectoryRequest:
    goal: GoalRequest
    route: Route
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float]
    acceleration_mps2: tuple[float, float, float]
    yaw_rad: float
    time_s: float
    received_peer_trajectories: tuple = ()


class LocalTrajectoryPlanner(Protocol):
    """Bridge boundary; a RACER implementation must return time-parameterized p/v/a/yaw.

    The diagnostic follower below is intentionally NOT an implementation of this
    interface. In particular it does not assert B-spline or swarm feasibility.
    """
    def plan(self, request: TrajectoryRequest): ...


class DiagnosticRouteFollower:
    """Slow position/yaw feedback for sensor/executor integration tests only."""
    def __init__(self, route: Route, goal: ObservationPose, cruise_mps=.35):
        if route.status != "OK" or not route.points or not 0 < cruise_mps <= .5:
            raise ValueError("diagnostic follower requires a valid route and slow speed")
        self.route, self.goal, self.cruise = route, goal, cruise_mps
        self.index = 1 if len(route.points) > 1 else 0

    def command(self, position, yaw):
        position = np.asarray(position)
        while self.index < len(self.route.points)-1 and math.dist(position, self.route.points[self.index]) < .12:
            self.index += 1
        delta = np.asarray(self.route.points[self.index])-position
        world = .8*delta
        world *= min(1., self.cruise/max(np.linalg.norm(world), 1e-9))
        c, s = math.cos(yaw), math.sin(yaw)
        body = np.array([c*world[0]+s*world[1], -s*world[0]+c*world[1], world[2]])
        yaw_error = math.atan2(math.sin(self.goal.yaw_rad-yaw), math.cos(self.goal.yaw_rad-yaw))
        return (*body, float(np.clip(1.2*yaw_error, -.5, .5)))

    def pose_reached(self, position, yaw, speed, up_z):
        yaw_error = math.atan2(math.sin(self.goal.yaw_rad-yaw), math.cos(self.goal.yaw_rad-yaw))
        return (math.dist(position, self.goal.position_m) <= .2 and abs(yaw_error) <= .2 and
                speed <= .15 and up_z >= math.cos(.2))
