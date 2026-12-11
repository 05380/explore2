"""Training-only frontier viewpoint teacher over the actual observed map.

No scene meshes, obstacle lists, simulator clearance oracle or future depth are
accepted. Version 1 searches horizontal routes at a fixed flight height. The
map stays 3D; this deliberately limited teacher does not claim 3D maneuvering.
Selected poses and routes are labels, never extra actor inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ViewpointGoal:
    key: tuple
    position: np.ndarray
    yaw: float
    expected_new_columns: int
    route_xy: np.ndarray
    assigned_step: int
    start_columns: float
    observed_columns: float = 0.
    aligned_since: int | None = None


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def route_search(safe, start, resolution, *, first_edge_allowed=None):
    """Bounded 8-connected search; diagonals may not cut blocked corners."""
    start = tuple(int(v) for v in start)
    parents, distances = {}, {}
    if not (0 <= start[0] < safe.shape[0] and 0 <= start[1] < safe.shape[1] and safe[start]):
        return parents, distances
    parents[start], distances[start] = None, 0.
    queue = [(0., start)]
    while queue:
        distance, cell = heapq.heappop(queue)
        if distance > distances[cell] + 1.e-8:
            continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            y, x = cell[0] + dy, cell[1] + dx
            if not (0 <= y < safe.shape[0] and 0 <= x < safe.shape[1] and safe[y, x]):
                continue
            if dy and dx and not (safe[cell[0], x] and safe[y, cell[1]]):
                continue
            if cell == start and first_edge_allowed is not None and not first_edge_allowed((y,x)):
                continue
            cost = distance + resolution * math.hypot(dx, dy)
            nxt = (y, x)
            if cost + 1.e-8 < distances.get(nxt, math.inf):
                distances[nxt], parents[nxt] = cost, cell
                heapq.heappush(queue, (cost, nxt))
    return parents, distances


def visibility_gain(positions_xy, yaws, occupied_xy, seen_xy, region_xy, region, origin_xy,
                    resolution, camera, *, free_xy=None, rays=13):
    """Predict unique first-seen XY columns; known obstacles occlude rays.

    Unknown is an expected information opportunity, never a safety certificate.
    One horizontal camera row is used; real gains are measured after execution.
    """
    positions_xy, yaws = np.asarray(positions_xy), np.asarray(yaws)
    pixels = np.linspace(0, int(camera['width']) - 1, rays)
    angles = yaws[:, None] + np.arctan((float(camera['cx']) - pixels[None]) / float(camera['fx']))
    relative = angles - yaws[:, None]
    axial = np.arange(max(resolution*.5, float(camera['min_depth_m'])), float(camera['max_depth_m']) + .01, resolution*.5)
    radial = axial[None, None] / np.cos(relative)[..., None]
    xy = positions_xy[:, None, None] + np.stack((np.cos(angles), np.sin(angles)), -1)[:, :, None] * radial[..., None]
    cells = np.floor((xy - origin_xy) / resolution).astype(np.int64)
    x, y = cells[..., 0], cells[..., 1]
    height, width = occupied_xy.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    xx, yy = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    if free_xy is None:
        free_xy = seen_xy & ~occupied_xy
    traversable = inside & free_xy[yy, xx]
    prefix = np.concatenate((np.ones((*traversable.shape[:-1], 1), bool),
                             np.logical_and.accumulate(traversable, axis=-1)[..., :-1]), axis=-1)
    # Only the first unknown cell on a ray is counted. Unknown cells may hide
    # obstacles; a teacher must not count imagined visibility through them.
    novel = inside & prefix & ~occupied_xy[yy, xx] & ~seen_xy[yy, xx] & (region_xy[yy, xx] == region)
    indices = np.where(novel, y * width + x, -1).reshape(len(yaws), -1)
    indices.sort(axis=-1)
    return ((indices >= 0) & np.concatenate((np.ones((len(yaws), 1), bool), np.diff(indices, axis=-1) != 0), axis=-1)).sum(-1)


def normalize_teacher_command(command, vehicle):
    result = np.asarray(command, dtype=np.float32).copy()
    result[..., 0] /= np.where(result[..., 0] >= 0, vehicle['max_speed_mps'], vehicle['max_reverse_speed_mps'])
    result[..., 1] /= vehicle['max_lateral_speed_mps']
    result[..., 2] /= vehicle['max_vertical_speed_mps']
    result[..., 3] /= vehicle['max_yaw_rate_rps']
    return np.clip(result, -1., 1.)


class ObservedViewpointTeacher:
    def __init__(self, mapper, vehicle, camera, *, policy_hz=10., gamma_per_second=.99, settings=None):
        defaults = dict(version='observed_viewpoint_teacher_v1', height_m=1.5, planning_radius_m=7.,
                        replan_seconds=1., max_positions=32, yaw_bins=16, cruise_mps=.8,
                        min_gain_columns=3, scan_yaw_rate_rps=.8, initial_scan_seconds=8.,
                        goal_timeout_seconds=18., reached_distance_m=.4, reached_yaw_rad=.25,
                        observation_hold_seconds=.3, reward_scale=.25, potential_weight=1.,
                        arrival_reward=2., imitation_initial_weight=.1, imitation_decay_transitions=1000000)
        defaults.update(settings or {})
        self.cfg, self.mapper, self.vehicle, self.camera = defaults, mapper, dict(vehicle), dict(camera)
        if defaults['version'] != 'observed_viewpoint_teacher_v1':
            raise ValueError('unknown observed viewpoint teacher version')
        for key in ('height_m', 'planning_radius_m', 'replan_seconds', 'max_positions', 'yaw_bins', 'cruise_mps',
                    'min_gain_columns', 'scan_yaw_rate_rps', 'initial_scan_seconds', 'goal_timeout_seconds',
                    'reached_distance_m', 'reached_yaw_rad', 'observation_hold_seconds', 'reward_scale',
                    'potential_weight', 'arrival_reward', 'imitation_initial_weight', 'imitation_decay_transitions'):
            if not math.isfinite(float(defaults[key])) or float(defaults[key]) <= 0:
                raise ValueError(f'invalid teacher setting: {key}')
        if defaults['cruise_mps'] > vehicle['cruise_speed_mps'] or defaults['scan_yaw_rate_rps'] > vehicle['max_yaw_rate_rps']:
            raise ValueError('teacher command exceeds vehicle limits')
        self.worlds, self.agents, self.hz = mapper.worlds, mapper.agents, float(policy_hz)
        self.gamma = float(gamma_per_second)
        if not 0 < self.gamma <= 1:
            raise ValueError('invalid teacher discount')
        self.device, self.resolution = mapper.device, mapper.resolution
        self.origin = mapper.origin_xyz.detach().cpu().numpy()
        self.region_xy = mapper.region_ids[0].detach().cpu().numpy()
        self.epochs = np.full(self.worlds, -1, dtype=np.int64)
        self.goals = [[None] * self.agents for _ in range(self.worlds)]
        self.completed = [[set() for _ in range(self.agents)] for _ in range(self.worlds)]
        self.next_plan = np.zeros((self.worlds, self.agents), dtype=np.int64)
        self.episode_start = np.zeros(self.worlds, dtype=np.int64)
        self.previous_regions = np.full((self.worlds, self.agents), -1, dtype=np.int64)
        self.planes = None
        self.plane_step = -100000
        self.events, self.last = [], None
        self.timings = dict(planning_seconds=0., action_calls=0, replans=0)
        radius = .5 * math.sqrt(sum(float(v)**2 for v in vehicle['dimensions_m']))
        self.center_clearance = radius + float(vehicle['obstacle_surface_clearance_m'])
        reach = int(math.ceil(self.center_clearance / self.resolution))
        offsets = np.arange(-reach, reach + 1)
        yy, xx = np.meshgrid(offsets, offsets, indexing='ij')
        # Entire-voxel clearance, not just distance between voxel centers.
        required = self.resolution * np.sqrt(np.maximum(np.abs(xx)-1, 0)**2 + np.maximum(np.abs(yy)-1, 0)**2)
        self.kernel = torch.as_tensor((required < self.center_clearance).astype(np.float32), device=self.device)[None, None]
        self.pad = reach

    def reset_indices(self, world_ids, step=0):
        for world in world_ids:
            self.goals[world] = [None] * self.agents
            self.completed[world] = [set() for _ in range(self.agents)]
            self.next_plan[world] = 0
            self.episode_start[world] = step
            self.previous_regions[world] = -1
        self.plane_step = -100000

    def _planes(self, step):
        interval = max(1, round(self.hz * self.cfg['replan_seconds']))
        if self.planes is not None and step - self.plane_step < interval:
            return self.planes
        m, z = self.mapper, self.cfg['height_m']
        half_height = .5 * self.vehicle['dimensions_m'][2] + .08
        lower = int(math.floor((z-half_height-self.origin[2]) / self.resolution))
        upper = int(math.floor((z+half_height-self.origin[2]) / self.resolution)) + 1
        if lower < 0 or upper > m.shape_zyx[0]:
            raise ValueError('teacher height lies outside map')
        body_free = (m.state[:, lower:upper] == 0).all(1)
        body_occupied = (m.state[:, lower:upper] == 1).any(1)
        z_centers = self.origin[2] + (torch.arange(m.shape_zyx[0], device=self.device) + .5) * self.resolution
        # The known flat floor z=0 is handled by the fixed flight height. It is
        # not an upright obstacle; no scene obstacle geometry is consulted.
        band = (z_centers >= self.resolution) & (z_centers >= z-self.center_clearance) & (z_centers <= z+self.center_clearance)
        occupied_band = (m.state[:, band] == 1).any(1)
        blocked = ~body_free | occupied_band
        padded = F.pad(blocked.float()[:, None], (self.pad,)*4, value=1.)
        safe = F.conv2d(padded, self.kernel).squeeze(1) == 0
        self.planes = tuple(v.detach().cpu().numpy().copy() for v in (safe, body_occupied, m.seen_columns, body_free))
        self.plane_step = step
        return self.planes

    def _cell(self, xy):
        x, y = np.floor((np.asarray(xy) - self.origin[:2]) / self.resolution).astype(int)
        return int(y), int(x)

    def _center(self, cell):
        return self.origin[:2] + (np.asarray(cell)[::-1] + .5) * self.resolution

    def _select(self, world, agent, state, region, step, planes):
        started = time.monotonic()
        safe, occupied, seen, free = (p[world] for p in planes)
        position = state[agent, :3]
        start = self._cell(position[:2])
        radius = int(math.ceil(self.cfg['planning_radius_m'] / self.resolution))
        y0, x0 = max(0, start[0]-radius), max(0, start[1]-radius)
        y1, x1 = min(safe.shape[0], start[0]+radius+1), min(safe.shape[1], start[1]+radius+1)
        local = safe[y0:y1, x0:x1].copy()
        # Other agents are dynamic obstacles, independently of map fusion.
        yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing='ij')
        cells_xy = self.origin[:2] + (np.stack((xx, yy), -1) + .5) * self.resolution
        peer_center = self.vehicle['inter_drone_surface_clearance_m'] + math.hypot(*self.vehicle['dimensions_m'][:2])
        for peer in range(self.agents):
            if peer != agent:
                local &= np.linalg.norm(cells_xy - state[peer, :2], axis=-1) >= peer_center + self.resolution/math.sqrt(2)
        start_local=(start[0]-y0,start[1]-x0)
        goal_safe=local.copy()
        peer_positions=np.delete(state[:,:2],agent,axis=0)
        # A conservative whole-cell peer mask can cover a currently safe
        # measured position. Recover only from that exact position, through a
        # checked outward first edge; never mark unknown/occupied map free.
        measured_peer_safe=bool((np.linalg.norm(peer_positions-position[:2],axis=-1)>=peer_center).all())
        if measured_peer_safe and safe[start]:
            local[start_local]=True
        parents, distances = route_search(local,start_local,self.resolution,
            first_edge_allowed=lambda c:self._peer_segment_safe(position[:2],self._center((c[0]+y0,c[1]+x0)),peer_positions))
        nodes = [c for c in parents if goal_safe[c] and self.region_xy[c[0]+y0, c[1]+x0] == region
                 and distances[c] <= self.cfg['planning_radius_m']]
        nodes.sort(key=lambda c: (distances[c], c))
        if len(nodes) > self.cfg['max_positions']:
            nodes = [nodes[i] for i in np.linspace(0, len(nodes)-1, int(self.cfg['max_positions'])).astype(int)]
        if not nodes:
            self.events.append(dict(event='no_route',world=world,agent=agent,step=step,
                                    start_map_safe=bool(safe[start]),measured_peer_safe=measured_peer_safe,
                                    reachable_cells=len(parents)))
            self.timings['planning_seconds'] += time.monotonic()-started
            self.timings['replans'] += 1
            return None
        yaw_bins = int(self.cfg['yaw_bins'])
        yaw = np.tile(np.arange(yaw_bins) * (2*math.pi/yaw_bins), len(nodes))
        positions = np.repeat(np.asarray([self._center((c[0]+y0, c[1]+x0)) for c in nodes]), yaw_bins, axis=0)
        gains = visibility_gain(positions, yaw, occupied, seen, self.region_xy, region,
                                self.origin[:2], self.resolution, self.camera, free_xy=free)
        current_yaw = self._yaw(state[agent, 3:7])
        costs = 1 + np.repeat([distances[c] for c in nodes], yaw_bins)/self.cfg['cruise_mps'] + np.abs(wrap(yaw-current_yaw))
        scores = gains / costs
        for i in range(len(scores)):
            cell = nodes[i//yaw_bins]
            if (cell[0]+y0, cell[1]+x0, i % yaw_bins) in self.completed[world][agent]:
                scores[i] = -1
        scores[gains < self.cfg['min_gain_columns']] = -1
        best = int(np.argmax(scores))
        goal = None
        if scores[best] > 0:
            cell = nodes[best//yaw_bins]
            key = (cell[0]+y0, cell[1]+x0, best % yaw_bins)
            route = []
            cursor = cell
            while cursor is not None:
                route.append(self._center((cursor[0]+y0, cursor[1]+x0)))
                cursor = parents[cursor]
            route.reverse()
            route[0]=position[:2].copy()
            goal = ViewpointGoal(key, np.array([*positions[best], self.cfg['height_m']]),
                                 float(wrap(yaw[best])), int(gains[best]), np.asarray(route), step, float(seen.sum()))
            self.events.append(dict(event='selected', step=step, world=world, agent=agent,
                                    epoch=int(self.epochs[world]), region=int(region), key=list(key),
                                    position=goal.position.tolist(), yaw=goal.yaw, expected_new_columns=goal.expected_new_columns,
                                    path_length_m=distances[cell], route_xy=goal.route_xy.tolist()))
        self.timings['planning_seconds'] += time.monotonic()-started
        self.timings['replans'] += 1
        return goal

    @staticmethod
    def _yaw(q):
        w, x, y, z = q
        return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    def _line_safe(self, world, a, b, safe):
        count = max(2, int(math.ceil(np.linalg.norm(b-a)/(self.resolution*.25))))
        cells = np.asarray([self._cell(p) for p in np.linspace(a, b, count)])
        y, x = cells.T
        inside = (y >= 0) & (y < safe.shape[1]) & (x >= 0) & (x < safe.shape[2])
        return bool(inside.all() and safe[world, y, x].all())

    def _peer_segment_safe(self, a, b, peer_positions):
        segment = b-a
        length_sq = float(np.dot(segment, segment))
        fraction = np.clip(((peer_positions-a)*segment).sum(-1)/max(length_sq, 1.e-8), 0., 1.)
        closest = a+fraction[:, None]*segment
        physical = self.vehicle['inter_drone_surface_clearance_m'] + math.hypot(*self.vehicle['dimensions_m'][:2])
        initial=np.linalg.norm(peer_positions-a,axis=-1)
        required=np.minimum(initial,physical+.15)
        return bool((initial>=physical-1.e-6).all() and
                    (np.linalg.norm(peer_positions-closest,axis=-1)>=required-1.e-6).all())

    def act(self, states_local, active_regions, step, *, depth_history=None):
        state = torch.as_tensor(states_local).detach().cpu().numpy().copy()
        regions = torch.as_tensor(active_regions).detach().cpu().numpy()
        epochs = self.mapper.map_epoch.detach().cpu().numpy()
        changed = np.flatnonzero(epochs != self.epochs)
        if len(changed):
            self.reset_indices(changed, step)
            self.epochs[changed] = epochs[changed]
        for world, agent in np.argwhere(regions != self.previous_regions):
            self.goals[world][agent] = None
            self.next_plan[world, agent] = step
        self.previous_regions[:] = regions
        planes = self._planes(step)
        command = np.zeros((self.worlds, self.agents, 4), np.float32)
        mask = np.zeros_like(command, dtype=bool)
        status = [['scan']*self.agents for _ in range(self.worlds)]
        active_goals = [[None]*self.agents for _ in range(self.worlds)]
        before = np.zeros((self.worlds, self.agents), np.float32)
        for world in range(self.worlds):
            for agent in range(self.agents):
                position = state[world, agent, :3]
                yaw = self._yaw(state[world, agent, 3:7])
                goal = self.goals[world][agent]
                if goal and step-goal.assigned_step > self.hz*self.cfg['goal_timeout_seconds']:
                    self.completed[world][agent].add(goal.key)
                    self.events.append(dict(event='timeout', world=world, agent=agent, step=step, key=list(goal.key)))
                    self.goals[world][agent], goal = None, None
                bootstrap = step-self.episode_start[world] < self.hz*self.cfg['initial_scan_seconds']
                if goal is None and not bootstrap and step >= self.next_plan[world, agent]:
                    goal = self._select(world, agent, state[world], regions[world, agent], step, planes)
                    self.goals[world][agent] = goal
                    self.next_plan[world, agent] = step + round(self.hz*self.cfg['replan_seconds'])
                if goal is None:
                    command[world, agent, 3] = self.cfg['scan_yaw_rate_rps']
                    # No route is NOT a velocity-zero demonstration.
                    mask[world, agent, 3] = True
                    continue
                active_goals[world][agent] = goal
                before[world, agent] = self._potential(goal, position, yaw)
                distance = np.linalg.norm(position[:2]-goal.position[:2])
                if distance < self.cfg['reached_distance_m']:
                    error = float(wrap(goal.yaw-yaw))
                    command[world, agent, 3] = np.clip(2*error, -1, 1)
                    status[world][agent] = 'observe'
                else:
                    nearest = int(np.argmin(np.linalg.norm(goal.route_xy-position[:2], axis=-1)))
                    target = None
                    peer_positions = np.delete(state[world, :, :2], agent, axis=0)
                    for j in range(nearest, len(goal.route_xy)):
                        p = goal.route_xy[j]
                        if np.linalg.norm(p-position[:2]) > 1.2:
                            break
                        if self._line_safe(world, position[:2], p, planes[0]) and self._peer_segment_safe(position[:2], p, peer_positions):
                            target = p
                    if target is None or np.linalg.norm(target-position[:2]) < .1:
                        self.completed[world][agent].add(goal.key)
                        self.goals[world][agent] = None
                        command[world, agent, 3] = self.cfg['scan_yaw_rate_rps']
                        mask[world, agent, 3] = True
                        active_goals[world][agent] = None
                        status[world][agent] = 'invalid_route'
                        continue
                    delta = target-position[:2]
                    error = float(wrap(math.atan2(delta[1], delta[0])-yaw))
                    command[world, agent, 3] = np.clip(2*error, -1, 1)
                    if abs(error) < .6:
                        command[world, agent, 0] = min(self.cfg['cruise_mps'], 1.2*np.linalg.norm(delta))*max(0., math.cos(error))
                    status[world][agent] = 'navigate'
                command[world, agent, 2] = np.clip(self.cfg['height_m']-position[2], -.25, .25)
                mask[world, agent] = True
        # Candidate commands are checked against peer motion, not scene truth.
        for world in range(self.worlds):
            yaw = np.asarray([self._yaw(q) for q in state[world, :, 3:7]])
            velocity = np.stack((np.cos(yaw)*command[world, :, 0], np.sin(yaw)*command[world, :, 0]), -1)
            for a in range(self.agents):
                for b in range(a):
                    delta = state[world, a, :2]-state[world, b, :2]
                    dv = velocity[a]-velocity[b]
                    closest = np.clip(-np.dot(delta, dv)/max(np.dot(dv, dv), 1.e-8), 0, 3.)
                    gap = np.linalg.norm(delta+closest*dv)-math.hypot(*self.vehicle['dimensions_m'][:2])
                    if gap < self.vehicle['inter_drone_surface_clearance_m']:
                        # A deterministic priority breaks mutual stopping.
                        # The moving lower-index agent's short route segment
                        # was separately checked against stationary peers.
                        command[world, a, :2] = 0
                        mask[world, a, :3] = False
                        velocity[a] = 0
                        status[world][a] = 'peer_yield'
        if depth_history is not None:
            depth = torch.as_tensor(depth_history).detach().cpu().numpy()[:, :, -1]
            height, width = depth.shape[-2:]
            distance = depth[..., height//3:2*height//3, width//3:2*width//3].min(axis=(-2, -1))*self.mapper.far
            braking = np.sqrt(2*self.vehicle['max_acceleration_mps2']*np.maximum(distance-self.center_clearance-.3, 0))
            command[..., 0] = np.minimum(command[..., 0], braking)
        actions = normalize_teacher_command(command, self.vehicle)
        self.last = dict(goals=active_goals, before=before, step=step, statuses=status, mask=mask.copy())
        self.timings['action_calls'] += 1
        return dict(actions=torch.as_tensor(actions, device=self.device),
                    mask=torch.as_tensor(mask, device=self.device), statuses=status, command=command,
                    selected_goals=sum(g is not None for row in active_goals for g in row))

    def _potential(self, goal, position, yaw):
        path = goal.route_xy
        nearest = int(np.argmin(np.linalg.norm(path-position[:2], axis=-1)))
        remaining = np.linalg.norm(path[nearest]-position[:2]) + np.linalg.norm(np.diff(path[nearest:], axis=0), axis=-1).sum()
        distance_value = 1-min(float(remaining)/self.cfg['planning_radius_m'], 1.)
        return distance_value + .2*.5*(1+math.cos(goal.yaw-yaw))

    def transition(self, info):
        """Frozen-goal shaping; no reward for changing or repeating a goal."""
        if self.last is None:
            raise RuntimeError('teacher act must precede transition')
        position = info['position_local'].detach().cpu().numpy()
        quaternion = info['orientation_wxyz'].detach().cpu().numpy()
        done = (info['terminated'] | info['truncated']).detach().cpu().numpy()
        columns = info['assigned_new_columns'].detach().cpu().numpy()
        potential = np.zeros((self.worlds, self.agents), np.float32)
        bonus, arrived = np.zeros_like(potential), np.zeros((self.worlds, self.agents), bool)
        after_step = self.last['step']+1
        for world in range(self.worlds):
            for agent in range(self.agents):
                goal = self.last['goals'][world][agent]
                if goal is None:
                    continue
                yaw = self._yaw(quaternion[world, agent])
                successor = 0. if done[world] else self._potential(goal, position[world, agent], yaw)
                potential[world, agent] = self.cfg['potential_weight'] * (
                    self.gamma**(1/self.hz)*successor-self.last['before'][world, agent])
                goal.observed_columns += float(columns[world, agent])
                aligned = np.linalg.norm(position[world, agent, :2]-goal.position[:2]) < self.cfg['reached_distance_m'] and abs(wrap(goal.yaw-yaw)) < self.cfg['reached_yaw_rad']
                goal.aligned_since = (after_step if goal.aligned_since is None else goal.aligned_since) if aligned else None
                if not done[world] and aligned and after_step-goal.aligned_since >= self.hz*self.cfg['observation_hold_seconds']:
                    arrived[world, agent] = goal.observed_columns >= self.cfg['min_gain_columns']
                    if goal.key not in self.completed[world][agent]:
                        bonus[world, agent] = self.cfg['arrival_reward']*arrived[world, agent]
                    self.completed[world][agent].add(goal.key)
                    self.goals[world][agent] = None
                    self.events.append(dict(event='observed', world=world, agent=agent, step=after_step,
                                            key=list(goal.key), actual_assigned_new_columns=goal.observed_columns,
                                            rewarded=bool(arrived[world, agent])))
        return torch.as_tensor((potential+bonus)*self.cfg['reward_scale'], device=self.device), dict(
            arrivals=arrived, teacher_potential=torch.as_tensor(potential, device=self.device),
            teacher_arrival=torch.as_tensor(bonus, device=self.device))
