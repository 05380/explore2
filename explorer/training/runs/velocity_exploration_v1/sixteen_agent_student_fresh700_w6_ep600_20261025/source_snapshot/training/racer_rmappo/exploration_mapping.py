"""Sensor-only occupancy for exploration_v3. No scene/obstacle input is accepted.

Depth is metric axial (distance_to_image_plane) or radial (distance_to_camera).
Confirmed MISS rays provide bounded free evidence; INVALID stays unknown.
A surveyed launch volume is
explicit prior knowledge, tracked separately and excluded from novelty credit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import math
import numpy as np
from .depth_returns import HIT, MISS, classify_depth_returns

UNKNOWN, FREE, OCCUPIED = -1, 0, 1
LOG_ODDS_CLASSIFICATION = "log_odds_thresholds_v1"
MARGIN_HYSTERESIS_CLASSIFICATION = "margin_hysteresis_v1"


def validate_classification_config(config):
    if config is None:
        return {"version": LOG_ODDS_CLASSIFICATION}
    if not isinstance(config, Mapping) or "version" not in config:
        raise ValueError("map classification version required")
    config = dict(config)
    if config["version"] == LOG_ODDS_CLASSIFICATION:
        if set(config) != {"version"}:
            raise ValueError("threshold classification has no configurable fields")
        return config
    required = {
        "version",
        "free_enter_log_odds",
        "occupied_enter_log_odds",
        "occupied_to_free_log_odds",
        "free_to_occupied_log_odds",
    }
    if config["version"] != MARGIN_HYSTERESIS_CLASSIFICATION or set(config) != required:
        raise ValueError("unknown map classification protocol")
    values = [config[key] for key in required if key != "version"]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("classification thresholds must be numeric")
    if not np.isfinite(values).all():
        raise ValueError("classification thresholds must be finite")
    if not (
        config["occupied_to_free_log_odds"]
        < config["free_enter_log_odds"]
        < config["occupied_enter_log_odds"]
        < config["free_to_occupied_log_odds"]
    ):
        raise ValueError("classification thresholds must define positive hysteresis margins")
    return config


@dataclass(frozen=True)
class MapSpec:
    origin: tuple[float, float, float]
    shape: tuple[int, int, int]
    resolution: float = 0.5
    frame_id: str = "world"

    def __post_init__(self):
        if (len(self.origin) != 3 or len(self.shape) != 3 or
                not np.isfinite(self.origin).all() or
                not math.isfinite(self.resolution) or self.resolution <= 0 or
                any(int(n) != n or n <= 0 for n in self.shape) or not self.frame_id):
            raise ValueError("invalid map geometry/frame")

    @property
    def upper(self):
        return np.asarray(self.origin) + np.asarray(self.shape) * self.resolution

    def index(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("point must be a finite 3-vector")
        idx = np.floor((point - self.origin) / self.resolution).astype(int)
        return tuple(int(i) for i in idx)

    def contains(self, idx):
        return all(0 <= i < n for i, n in zip(idx, self.shape))

    def center(self, idx):
        return np.asarray(self.origin) + (np.asarray(idx) + 0.5) * self.resolution


@dataclass(frozen=True)
class FrameStamp:
    episode_id: str
    drone_id: str
    sequence: int
    time_s: float

    def __post_init__(self):
        if (not self.episode_id or not self.drone_id or self.sequence < 0 or
                int(self.sequence) != self.sequence or not math.isfinite(self.time_s) or self.time_s < 0):
            raise ValueError("invalid frame identity/time")


@dataclass(frozen=True)
class MapSnapshot:
    spec: MapSpec
    episode_id: str
    revision: int
    time_s: float
    state: np.ndarray
    sensor_seen: np.ndarray
    trusted_launch: np.ndarray


@dataclass(frozen=True)
class FusionResult:
    accepted: bool
    reason: str
    revision: int
    valid_rays: int = 0
    new_sensor_voxels: int = 0
    free_updates: int = 0
    occupied_updates: int = 0


def rotation_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("expected a unit wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def project_depth_rays(depth, position, quaternion, camera: Mapping, kind: str, stride: int):
    """Return starts, bounded endpoints and HIT mask in world coordinates.

    MISS endpoints are free-only. INVALID pixels have no ray. No ray starts
    inside the configured sensor blind zone or extends past its usable range.
    """
    if kind not in ("distance_to_image_plane", "distance_to_camera"):
        raise ValueError("unknown metric depth convention")
    if int(stride) != stride or stride < 1:
        raise ValueError("pixel stride must be a positive integer")
    depth = np.asarray(depth)
    if depth.shape != (int(camera["height"]), int(camera["width"])):
        raise ValueError("depth dimensions do not match calibration")
    position = np.asarray(position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("invalid body position")
    rot = rotation_wxyz(quaternion)
    fx, fy, cx, cy = (float(camera[k]) for k in ("fx", "fy", "cx", "cy"))
    near, far = float(camera["min_depth_m"]), float(camera["max_depth_m"])
    if not np.isfinite([fx, fy, cx, cy, near, far]).all() or min(fx, fy, near) <= 0 or far <= near:
        raise ValueError("invalid calibration/range")
    forward = np.asarray(camera["forward_axis_body"], dtype=float)
    up = np.asarray(camera["up_axis_body"], dtype=float)
    mount = np.asarray(camera["mount_position_body_m"], dtype=float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (forward, up, mount)):
        raise ValueError("invalid camera extrinsics")
    if min(np.linalg.norm(forward), np.linalg.norm(up)) < 1e-8:
        raise ValueError("zero camera axis")
    forward = forward / np.linalg.norm(forward)
    up = up / np.linalg.norm(up)
    if abs(np.dot(forward, up)) > 1e-5:
        raise ValueError("camera axes must be orthogonal")
    right = np.cross(forward, up)  # body +X forward, +Z up => image right is -Y
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    d = depth[::stride, ::stride].astype(float)
    status = classify_depth_returns(d, camera)
    valid = (status == HIT) | (status == MISS)
    hit_mask = status[valid] == HIT
    d, u, v = np.where(hit_mask, d[valid], far), u[valid], v[valid]
    rays = (forward[None, :] + ((u-cx)/fx)[:, None]*right - ((v-cy)/fy)[:, None]*up)
    if kind == "distance_to_camera":
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    camera_position = position + rot @ mount
    world_rays = rays @ rot.T
    return (camera_position + near*world_rays,
            camera_position + d[:, None]*world_rays, hit_mask)


def project_depth(depth, position, quaternion, camera: Mapping, kind: str, stride: int):
    """Compatibility surface-only projection (MISS is not a surface point)."""
    starts, ends, hits = project_depth_rays(depth, position, quaternion, camera, kind, stride)
    return starts[hits], ends[hits]


def ray_cells(spec: MapSpec, start, end):
    """Voxel DDA clipped to map bounds; visits traversed cells, never beyond end.

    Zero-measure cells at exact edge/corner crossings are omitted. Planning
    separately inflates occupied AND unknown cells, so this is not a collision
    checker and cannot certify corner cutting.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    enter, leave = 0., 1.
    lower, upper = np.asarray(spec.origin), spec.upper
    for axis in range(3):
        if abs(delta[axis]) < 1e-12:
            if not lower[axis] <= start[axis] < upper[axis]:
                return []
        else:
            a, b = (lower[axis]-start[axis])/delta[axis], (upper[axis]-start[axis])/delta[axis]
            enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
    if enter > leave:
        return []
    # Stay inside the clipped segment; handle a zero-length measurement too.
    eps = min(1e-8, max(leave-enter, 0.) / 4)
    p = start + (enter+eps)*delta
    q = start + (leave-eps)*delta
    p = np.clip(p, lower+1e-10, upper-1e-10)
    q = np.clip(q, lower+1e-10, upper-1e-10)
    cell, last = np.asarray(spec.index(p)), np.asarray(spec.index(q))
    direction = q-p
    step = np.sign(direction).astype(int)
    t_delta = np.full(3, np.inf)
    t_next = np.full(3, np.inf)
    for axis in range(3):
        if step[axis]:
            boundary = lower[axis] + (cell[axis] + (step[axis] > 0))*spec.resolution
            t_next[axis] = (boundary-p[axis])/direction[axis]
            t_delta[axis] = spec.resolution/abs(direction[axis])
    cells = []
    for _ in range(int(np.abs(last-cell).sum())+2):
        if not spec.contains(cell):
            break
        cells.append(tuple(int(i) for i in cell))
        if np.array_equal(cell, last):
            break
        axes = np.flatnonzero(t_next <= t_next.min()+1e-12)
        cell[axes] += step[axes]
        t_next[axes] += t_delta[axes]
    return cells


def _ray_cells_mask(spec: MapSpec, starts, ends):
    """Union of finite ray segments, with the scalar ``ray_cells`` DDA semantics.

    Vectorize over rays, not distance samples: clipping, endpoint nudges and
    simultaneous edge/corner steps stay identical to the scalar reference.
    The mask is only measured ray coverage, never a collision certificate.
    """
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    if (starts.ndim != 2 or starts.shape[1] != 3 or starts.shape != ends.shape or
            not np.isfinite(starts).all() or not np.isfinite(ends).all()):
        raise ValueError("expected matching finite (N, 3) ray endpoints")
    visited = np.zeros(spec.shape, dtype=bool)
    if not len(starts):
        return visited
    lower, upper = np.asarray(spec.origin), spec.upper
    delta = ends - starts
    enter, leave = np.zeros(len(starts)), np.ones(len(starts))
    valid = np.ones(len(starts), dtype=bool)
    for axis in range(3):
        moving = np.abs(delta[:, axis]) >= 1e-12
        valid &= moving | ((starts[:, axis] >= lower[axis]) & (starts[:, axis] < upper[axis]))
        a, b = np.zeros(len(starts)), np.zeros(len(starts))
        np.divide(lower[axis] - starts[:, axis], delta[:, axis], out=a, where=moving)
        np.divide(upper[axis] - starts[:, axis], delta[:, axis], out=b, where=moving)
        enter[moving] = np.maximum(enter[moving], np.minimum(a[moving], b[moving]))
        leave[moving] = np.minimum(leave[moving], np.maximum(a[moving], b[moving]))
    valid &= enter <= leave
    starts, delta, enter, leave = starts[valid], delta[valid], enter[valid], leave[valid]
    if not len(starts):
        return visited
    eps = np.minimum(1e-8, np.maximum(leave - enter, 0.) / 4)
    p = np.clip(starts + (enter + eps)[:, None] * delta, lower + 1e-10, upper - 1e-10)
    q = np.clip(starts + (leave - eps)[:, None] * delta, lower + 1e-10, upper - 1e-10)
    cell = np.floor((p - lower) / spec.resolution).astype(int)
    last = np.floor((q - lower) / spec.resolution).astype(int)
    direction = q - p
    step = np.sign(direction).astype(int)
    t_next, t_delta = np.full(p.shape, np.inf), np.full(p.shape, np.inf)
    for axis in range(3):
        moving = step[:, axis] != 0
        boundary = lower[axis] + (cell[moving, axis] + (step[moving, axis] > 0)) * spec.resolution
        t_next[moving, axis] = (boundary - p[moving, axis]) / direction[moving, axis]
        t_delta[moving, axis] = spec.resolution / np.abs(direction[moving, axis])
    remaining = np.abs(last - cell).sum(axis=1) + 2
    while len(cell):
        inside = np.all((cell >= 0) & (cell < spec.shape), axis=1)
        visited[tuple(cell[inside].T)] = True
        remaining -= 1
        active = inside & np.any(cell != last, axis=1) & (remaining > 0)
        cell, last, step = cell[active], last[active], step[active]
        t_next, t_delta, remaining = t_next[active], t_delta[active], remaining[active]
        if len(cell):
            axes = t_next <= t_next.min(axis=1)[:, None] + 1e-12
            cell += axes * step
            t_next[axes] += t_delta[axes]
    return visited


def first_unknown_cells_batched(spec: MapSpec, state, starts, ends):
    """First unknown per virtual ray, stopping at occupied cells.

    Same clipped DDA, endpoint nudges and simultaneous corner crossings as
    scalar ray_cells. Retain input ray order when constructing the hit set:
    downstream floating-point utility sums must not change with set insertion.
    This queries an observed snapshot; it never updates the measured map.
    """
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    if (starts.ndim != 2 or starts.shape[1] != 3 or starts.shape != ends.shape or
            not np.isfinite(starts).all() or not np.isfinite(ends).all()):
        raise ValueError("expected matching finite (N, 3) ray endpoints")
    if state.shape != spec.shape:raise ValueError("state and map geometry mismatch")
    first = np.full((len(starts),3), -1, dtype=int)
    if not len(starts):
        return set()
    lower, upper = np.asarray(spec.origin), spec.upper
    delta = ends - starts
    enter, leave = np.zeros(len(starts)), np.ones(len(starts))
    valid = np.ones(len(starts), dtype=bool)
    for axis in range(3):
        moving = np.abs(delta[:, axis]) >= 1e-12
        valid &= moving | ((starts[:, axis] >= lower[axis]) & (starts[:, axis] < upper[axis]))
        a, b = np.zeros(len(starts)), np.zeros(len(starts))
        np.divide(lower[axis] - starts[:, axis], delta[:, axis], out=a, where=moving)
        np.divide(upper[axis] - starts[:, axis], delta[:, axis], out=b, where=moving)
        enter[moving] = np.maximum(enter[moving], np.minimum(a[moving], b[moving]))
        leave[moving] = np.minimum(leave[moving], np.maximum(a[moving], b[moving]))
    valid &= enter <= leave
    ray_ids = np.flatnonzero(valid)
    starts, delta, enter, leave = starts[valid], delta[valid], enter[valid], leave[valid]
    if not len(starts):
        return set()
    eps = np.minimum(1e-8, np.maximum(leave - enter, 0.) / 4)
    p = np.clip(starts + (enter + eps)[:, None] * delta, lower + 1e-10, upper - 1e-10)
    q = np.clip(starts + (leave - eps)[:, None] * delta, lower + 1e-10, upper - 1e-10)
    cell = np.floor((p - lower) / spec.resolution).astype(int)
    last = np.floor((q - lower) / spec.resolution).astype(int)
    direction = q - p
    step = np.sign(direction).astype(int)
    t_next, t_delta = np.full(p.shape, np.inf), np.full(p.shape, np.inf)
    for axis in range(3):
        moving = step[:, axis] != 0
        boundary = lower[axis] + (cell[moving, axis] + (step[moving, axis] > 0)) * spec.resolution
        t_next[moving, axis] = (boundary - p[moving, axis]) / direction[moving, axis]
        t_delta[moving, axis] = spec.resolution / np.abs(direction[moving, axis])
    remaining = np.abs(last - cell).sum(axis=1) + 2
    while len(cell):
        inside = np.all((cell >= 0) & (cell < spec.shape), axis=1)
        values = np.full(len(cell), OCCUPIED, dtype=state.dtype)
        values[inside] = state[tuple(cell[inside].T)]
        unknown = inside & (values == UNKNOWN)
        first[ray_ids[unknown]] = cell[unknown]
        remaining -= 1
        active = inside & (values != UNKNOWN) & (values != OCCUPIED) & np.any(cell != last, axis=1) & (remaining > 0)
        ray_ids = ray_ids[active]
        cell, last, step = cell[active], last[active], step[active]
        t_next, t_delta, remaining = t_next[active], t_delta[active], remaining[active]
        if len(cell):
            axes = t_next <= t_next.min(axis=1)[:, None] + 1e-12
            cell += axes * step
            t_next[axes] += t_delta[axes]
    return {tuple(int(v) for v in row) for row in first if row[0] >= 0}


class ObservedVoxelMap:
    def __init__(self, spec: MapSpec, episode_id: str, classification=None):
        self.spec = spec
        self.classification = validate_classification_config(classification)
        self.reset(episode_id)

    def reset(self, episode_id):
        if not episode_id:
            raise ValueError("episode_id required")
        self.episode_id = str(episode_id)
        self.log_odds = np.zeros(self.spec.shape, dtype=np.float32)
        self.sensor_seen = np.zeros(self.spec.shape, dtype=bool)
        self.trusted_launch = np.zeros(self.spec.shape, dtype=bool)
        self._classified_state = np.full(self.spec.shape, UNKNOWN, dtype=np.int8)
        self.revision, self.time_s = 0, 0.
        self._watermarks = {}

    def add_surveyed_launch_box(self, lower, upper):
        """Explicit startup prior, BEFORE frames only; never derive this from scene truth."""
        if self.revision:
            raise ValueError("launch prior may only be installed before sensor fusion")
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (lower.shape != (3,) or upper.shape != (3,) or
                not np.isfinite([lower, upper]).all() or (lower >= upper).any() or
                (lower < self.spec.origin).any() or (upper > self.spec.upper).any()):
            raise ValueError("invalid surveyed launch box")
        # Only cells wholly contained in the declared box are trusted.
        lo = np.ceil((lower-self.spec.origin)/self.spec.resolution-1e-9).astype(int)
        hi = np.floor((upper-self.spec.origin)/self.spec.resolution+1e-9).astype(int)
        self.trusted_launch[tuple(slice(a, b) for a, b in zip(lo, hi))] = True

    def fuse(self, depth, position, quaternion, camera, stamp: FrameStamp,
             kind="distance_to_image_plane", stride=8, *, frame_valid=True):
        rejected=self._frame_rejection(stamp,frame_valid)
        if rejected is not None:return rejected
        starts, ends, hit_mask = project_depth_rays(depth, position, quaternion, camera, kind, stride)
        free = _ray_cells_mask(self.spec, starts, ends)
        occupied = np.zeros(self.spec.shape, dtype=bool)
        hits = np.floor((ends[hit_mask] - self.spec.origin) / self.spec.resolution).astype(int)
        inside = np.all((hits >= 0) & (hits < self.spec.shape), axis=1)
        occupied[tuple(hits[inside].T)] = True
        return self._apply_update_masks(free,occupied,len(ends),stamp)

    def fuse_update_masks(self,free,occupied,valid_rays,stamp:FrameStamp,*,frame_valid=True):
        """Apply measured masks produced by the exact batched projection backend."""
        rejected=self._frame_rejection(stamp,frame_valid)
        if rejected is not None:return rejected
        free=np.asarray(free);occupied=np.asarray(occupied)
        if (free.dtype!=bool or occupied.dtype!=bool or free.shape!=self.spec.shape or
                occupied.shape!=self.spec.shape or isinstance(valid_rays,bool) or not isinstance(valid_rays,(int,np.integer))
                or valid_rays<0):
            raise ValueError('invalid projected voxel update masks')
        return self._apply_update_masks(free.copy(),occupied.copy(),int(valid_rays),stamp)

    def _frame_rejection(self,stamp,frame_valid):
        if stamp.episode_id != self.episode_id:
            raise ValueError("frame belongs to a different episode")
        if not frame_valid:
            return FusionResult(False, "invalid_frame", self.revision)
        previous = self._watermarks.get(stamp.drone_id)
        if previous and (stamp.sequence <= previous[0] or stamp.time_s <= previous[1]):
            return FusionResult(False, "duplicate_or_stale", self.revision)
        return None

    def _apply_update_masks(self,free,occupied,valid_rays,stamp):
        free &= ~occupied  # hit wins within one frame; each cell updated once
        touched = free | occupied
        new_count = int(np.count_nonzero(touched & ~self.sensor_seen & ~self.trusted_launch))
        # Match scalar float32 -> float64 arithmetic before storing float32.
        self.log_odds[free] = np.maximum(-2., self.log_odds[free].astype(np.float64) - .4)
        self.log_odds[occupied] = np.minimum(3.5, self.log_odds[occupied].astype(np.float64) + .85)
        self.sensor_seen[touched] = True
        self._update_classified_state()
        self._watermarks[stamp.drone_id] = (stamp.sequence, stamp.time_s)
        self.revision += 1
        self.time_s = max(self.time_s, stamp.time_s)
        return FusionResult(True, "fused", self.revision, valid_rays, new_count,
                            int(np.count_nonzero(free)), int(np.count_nonzero(occupied)))

    def snapshot(self):
        if self.classification["version"] == MARGIN_HYSTERESIS_CLASSIFICATION:
            state = self._classified_state.copy()
            state[self.trusted_launch & ~self.sensor_seen] = FREE
        else:
            state = self._threshold_state()
        arrays = (state, self.sensor_seen.copy(), self.trusted_launch.copy())
        for a in arrays:
            a.setflags(write=False)
        return MapSnapshot(self.spec, self.episode_id, self.revision, self.time_s, *arrays)

    def _threshold_state(self):
        state = np.full(self.spec.shape, UNKNOWN, dtype=np.int8)
        state[self.trusted_launch] = FREE
        state[self.sensor_seen & (self.log_odds <= -.2)] = FREE
        # A trusted launch claim never overrides an actual obstacle return.
        state[self.sensor_seen & (self.log_odds >= .6)] = OCCUPIED
        state[self.sensor_seen & (self.log_odds > -.2) & (self.log_odds < .6)] = UNKNOWN
        return state

    def _update_classified_state(self):
        if self.classification["version"] != MARGIN_HYSTERESIS_CLASSIFICATION:
            return
        config = self.classification
        previous = self._classified_state
        state = previous.copy()
        state[~self.sensor_seen] = UNKNOWN
        unknown = self.sensor_seen & (previous == UNKNOWN)
        state[unknown & (self.log_odds <= config["free_enter_log_odds"])] = FREE
        state[unknown & (self.log_odds >= config["occupied_enter_log_odds"])] = OCCUPIED
        was_free = self.sensor_seen & (previous == FREE)
        state[was_free] = FREE
        state[
            was_free & (self.log_odds >= config["free_to_occupied_log_odds"])
        ] = OCCUPIED
        was_occupied = self.sensor_seen & (previous == OCCUPIED)
        state[was_occupied] = OCCUPIED
        state[
            was_occupied & (self.log_odds <= config["occupied_to_free_log_odds"])
        ] = FREE
        self._classified_state = state
