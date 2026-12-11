"""Optional discounted shaping toward a fixed assigned region, from telemetry only.

This is a learning signal, never a planner, candidate selector or coverage credit.
The first protocol keeps the assignment fixed within each episode. Time limits
bootstrap; only true termination zeroes the successor potential.
"""
from dataclasses import dataclass
import math

VERSION = 'assigned_region_potential_v1'


@dataclass(frozen=True)
class TaskPotential:
    weight: float
    distance_scale_m: float
    gamma: float

    @classmethod
    def from_config(cls, config, gamma):
        if config is None:
            return None
        if (set(config) != {'version', 'weight', 'distance_scale_m'} or
                config['version'] != VERSION):
            raise ValueError('unknown task potential protocol')
        for name, value in (('weight', config['weight']),
                            ('distance_scale_m', config['distance_scale_m']), ('gamma', gamma)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('invalid task potential ' + name)
        if gamma > 1:
            raise ValueError('invalid task potential gamma')
        return cls(float(config['weight']), float(config['distance_scale_m']), float(gamma))

    def transition(self, before_m, after_m, elapsed_s, *, terminated):
        for value in (before_m, after_m, elapsed_s):
            if not math.isfinite(value) or value < 0:
                raise ValueError('invalid task potential transition')
        if type(terminated) is not bool:
            raise ValueError('terminated must be a boolean')
        before = 1. - min(before_m / self.distance_scale_m, 1.)
        observed_after = 1. - min(after_m / self.distance_scale_m, 1.)
        after = 0. if terminated else observed_after
        discount = self.gamma ** elapsed_s
        reward = self.weight * (discount * after - before)
        return reward, dict(version=VERSION, distance_before_m=before_m,
            distance_after_m=after_m, potential_before=before,
            observed_potential_after=observed_after, successor_potential=after,
            discount=discount, terminated=terminated, reward=reward)
