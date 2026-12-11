"""Simulator-only reset goals. Never used as observed-map exploration goals."""
from __future__ import annotations

import copy
import math
import random
from typing import Mapping

from .isaac_scenarios import _segment_intersects_obstacle
from .rule_goals import LocalGoal


def _range(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must contain two finite ordered numbers')
    values = [float(v) for v in value]
    if not all(math.isfinite(v) for v in values) or values[0] > values[1]:
        raise ValueError(f'{name} must contain two finite ordered numbers')
    return values


def validate_clear_goal(position, yaw, isaac_cfg, clearance_m, *, allow_yaw_only=False):
    """Check a curriculum goal against static scene truth, including its path."""
    if len(position) != 3 or not all(math.isfinite(float(v)) for v in (*position, yaw)):
        raise ValueError('goal requires finite XYZ and yaw')
    if not math.isfinite(clearance_m) or clearance_m < 0:
        raise ValueError('path clearance must be finite and non-negative')
    scene = isaac_cfg['scene']
    margin = float(isaac_cfg['control']['reference_boundary_margin_m'])
    if any(not lo + margin <= p <= hi - margin for p, lo, hi in zip(
            position, scene['flight_bounds_min_m'], scene['flight_bounds_max_m'])):
        raise ValueError('goal outside controller reference bounds')
    tolerance = float(isaac_cfg['navigation_backend']['goal_position_tolerance_m'])
    if type(allow_yaw_only) is not bool:
        raise ValueError('allow_yaw_only must be a boolean')
    distance = math.dist(position, scene['spawn_position_m'])
    if distance <= tolerance:
        if not allow_yaw_only:
            raise ValueError('goal must start outside the position success sphere')
        # IsaacSingleDroneProbe.reset uses the identity orientation (yaw=0).
        # This opt-in is specifically for in-place rotation, not arbitrary
        # initially-near goals. Never accept an already jointly reached goal.
        yaw_error = abs(math.atan2(math.sin(yaw), math.cos(yaw)))
        yaw_tolerance = float(isaac_cfg['navigation_backend']['goal_yaw_tolerance_rad'])
        if distance > 1e-9 or yaw_error <= yaw_tolerance:
            raise ValueError('yaw-only goal must equal spawn and start outside yaw tolerance')
    if any(_segment_intersects_obstacle(scene['spawn_position_m'], position, obstacle, clearance_m)
           for obstacle in scene['obstacles']):
        raise ValueError('goal path intersects an inflated obstacle')


class RandomClearGoalProvider:
    """Independent RNG; radius, bearing, height and yaw sampled uniformly.

    Checkpoints preserve the next reset's sampling sequence, not a mid-flight
    physics state. Restore starts a new episode as the trainer always does.
    """
    def __init__(self, config: Mapping, isaac_cfg: Mapping):
        allowed = {'mode', 'seed', 'horizontal_distance_m', 'height_m', 'yaw_rad',
                   'path_clearance_m', 'max_attempts'}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f'unknown goal curriculum fields: {sorted(unknown)}')
        if config.get('mode') != 'random_clear_path':
            raise ValueError('goal curriculum mode must be random_clear_path')
        seed = config.get('seed')
        attempts = config.get('max_attempts', 1000)
        if type(seed) is not int or seed < 0:
            raise ValueError('goal seed must be a non-negative integer')
        if type(attempts) is not int or attempts < 1:
            raise ValueError('max_attempts must be a positive integer')
        radius = _range(config['horizontal_distance_m'], 'horizontal_distance_m')
        height = _range(config['height_m'], 'height_m')
        yaw = _range(config['yaw_rad'], 'yaw_rad')
        clearance = float(config.get('path_clearance_m', .5))
        tolerance = float(isaac_cfg['navigation_backend']['goal_position_tolerance_m'])
        if radius[0] <= tolerance:
            raise ValueError('minimum horizontal distance must exceed the position tolerance')
        if yaw[0] < -math.pi or yaw[1] > math.pi:
            raise ValueError('yaw range must lie within [-pi, pi]')
        margin = float(isaac_cfg['control']['reference_boundary_margin_m'])
        if (height[0] < isaac_cfg['scene']['flight_bounds_min_m'][2] + margin
                or height[1] > isaac_cfg['scene']['flight_bounds_max_m'][2] - margin):
            raise ValueError('height range outside controller reference bounds')
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError('path clearance must be finite and non-negative')
        self.config = dict(mode='random_clear_path', seed=seed, horizontal_distance_m=radius,
                           height_m=height, yaw_rad=yaw, path_clearance_m=clearance, max_attempts=attempts)
        self.isaac_cfg = copy.deepcopy(isaac_cfg)
        self.restart()

    def restart(self):
        self.rng = random.Random(self.config['seed'])
        self.sample_count = 0

    def reset(self):
        spawn = self.isaac_cfg['scene']['spawn_position_m']
        for _ in range(self.config['max_attempts']):
            radius = self.rng.uniform(*self.config['horizontal_distance_m'])
            bearing = self.rng.uniform(-math.pi, math.pi)
            position = (spawn[0] + radius * math.cos(bearing), spawn[1] + radius * math.sin(bearing),
                        self.rng.uniform(*self.config['height_m']))
            yaw = self.rng.uniform(*self.config['yaw_rad'])
            try:
                validate_clear_goal(position, yaw, self.isaac_cfg, self.config['path_clearance_m'])
            except ValueError:
                continue
            goal = LocalGoal(f'random_goal_{self.sample_count:08d}', position, yaw,
                             'simulator_curriculum', switch_reason='episode_reset')
            self.sample_count += 1
            return goal
        raise RuntimeError('no valid curriculum goal within max_attempts; check bounds and obstacles')

    def state_dict(self):
        return {'schema_version': 1, 'config': copy.deepcopy(self.config),
                'sample_count': self.sample_count, 'rng_state': self.rng.getstate()}

    def load_state_dict(self, state):
        if state.get('schema_version') != 1 or state.get('config') != self.config:
            raise ValueError('checkpoint goal curriculum differs from runtime configuration')
        count = state['sample_count']
        if type(count) is not int or count < 0:
            raise ValueError('invalid goal sample_count')
        def as_tuple(value):
            return tuple(as_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value
        self.rng.setstate(as_tuple(state['rng_state']))
        self.sample_count = count


def validate_goal_suite(config, isaac_cfg):
    """Normalize a fixed, precommitted list without consuming training RNG."""
    if config.get('schema_version') != 1 or not isinstance(config.get('cases'), list) or not config['cases']:
        raise ValueError('goal suite requires schema_version=1 and nonempty cases')
    clearance = float(config.get('path_clearance_m', .5))
    allow_yaw_only = config.get('allow_yaw_only', False)
    if type(allow_yaw_only) is not bool:
        raise ValueError('allow_yaw_only must be a boolean')
    ids, cases = set(), []
    for item in config['cases']:
        goal_id = item.get('id')
        group = item.get('group')
        if not isinstance(goal_id, str) or not goal_id or goal_id in ids:
            raise ValueError('goal suite IDs must be nonempty and unique')
        if not isinstance(group, str) or not group:
            raise ValueError('each goal suite case needs a group')
        position = [float(v) for v in item['position_m']]
        yaw = float(item['yaw_rad'])
        validate_clear_goal(position, yaw, isaac_cfg, clearance, allow_yaw_only=allow_yaw_only)
        ids.add(goal_id)
        cases.append(dict(id=goal_id, group=group, position_m=position, yaw_rad=yaw))
    result = dict(schema_version=1, name=str(config.get('name', 'held_out_goals')),
                  path_clearance_m=clearance, cases=cases)
    if allow_yaw_only:
        result['allow_yaw_only'] = True
    return result


class BalancedGoalProvider:
    """Visit every declared case once per independently shuffled block.

    Balance is by episode starts, not transitions or completed episodes. The
    remaining block and RNG state are saved for exact next-reset continuation.
    """
    def __init__(self, config: Mapping, isaac_cfg: Mapping):
        allowed = {'mode', 'seed', 'suite'}
        if set(config) - allowed or config.get('mode') != 'balanced_cases':
            raise ValueError('balanced curriculum requires mode, seed and suite only')
        seed = config.get('seed')
        if type(seed) is not int or seed < 0:
            raise ValueError('goal seed must be a non-negative integer')
        self.config = dict(mode='balanced_cases', seed=seed,
                           suite=validate_goal_suite(config['suite'], isaac_cfg))
        self.restart()

    def restart(self):
        self.rng = random.Random(self.config['seed'])
        self.sample_count = 0
        self.remaining_indices = []

    def reset(self):
        cases = self.config['suite']['cases']
        if not self.remaining_indices:
            self.remaining_indices = list(range(len(cases)))
            self.rng.shuffle(self.remaining_indices)
        case = cases[self.remaining_indices.pop()]
        goal = LocalGoal(f"balanced_{self.sample_count:08d}_{case['id']}",
                         tuple(case['position_m']), case['yaw_rad'],
                         'simulator_curriculum', switch_reason='episode_reset')
        self.sample_count += 1
        return goal

    def state_dict(self):
        return dict(schema_version=1, config=copy.deepcopy(self.config),
                    sample_count=self.sample_count, rng_state=self.rng.getstate(),
                    remaining_indices=list(self.remaining_indices))

    def load_state_dict(self, state):
        if state.get('schema_version') != 1 or state.get('config') != self.config:
            raise ValueError('checkpoint goal curriculum differs from runtime configuration')
        count = state.get('sample_count')
        remaining = state.get('remaining_indices')
        n = len(self.config['suite']['cases'])
        if (type(count) is not int or count < 0 or not isinstance(remaining, list)
                or any(type(i) is not int or not 0 <= i < n for i in remaining)
                or len(set(remaining)) != len(remaining)
                or len(remaining) != (-count) % n):
            raise ValueError('invalid balanced goal sampling state')
        def as_tuple(value):
            return tuple(as_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value
        rng = random.Random()
        rng.setstate(as_tuple(state['rng_state']))
        self.rng, self.sample_count = rng, count
        self.remaining_indices = list(remaining)


def make_goal_provider(config, isaac_cfg):
    providers = {'random_clear_path': RandomClearGoalProvider,
                 'balanced_cases': BalancedGoalProvider}
    if config.get('mode') not in providers:
        raise ValueError('unknown goal curriculum mode')
    return providers[config['mode']](config, isaac_cfg)
