"""Versioned reward over actual observed-map progress; no predicted gain input."""
from dataclasses import dataclass
import math

VERSION = 'measured_progress_v1'
ARRIVAL_VERSION = 'measured_progress_arrival_v2'


@dataclass(frozen=True)
class MeasuredProgressReward:
    connected_weight_per_m3: float
    voluntary_abandon_cost: float
    arrival_bonus: float = 0.
    max_arrivals_per_episode: int = 0
    version: str = VERSION

    @classmethod
    def from_config(cls, config):
        if config is None:
            return None  # Preserve the existing reward exactly for old tasks.
        base={'version','connected_weight_per_m3','voluntary_abandon_cost'}
        version=config.get('version') if isinstance(config,dict) else None
        required=base if version==VERSION else base|{'arrival_bonus','max_arrivals_per_episode'}
        if version not in (VERSION,ARRIVAL_VERSION) or set(config)!=required:
            raise ValueError('explicit versioned measured progress reward config required')
        values=[config['connected_weight_per_m3'],config['voluntary_abandon_cost']]
        if version==ARRIVAL_VERSION:values.append(config['arrival_bonus'])
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in values):
            raise ValueError('reward weights must be finite nonnegative numbers')
        maximum=config.get('max_arrivals_per_episode',0)
        if version==ARRIVAL_VERSION and (type(maximum) is not int or maximum<1):
            raise ValueError('arrival reward requires a positive integer episode cap')
        return cls(float(values[0]),float(values[1]),float(config.get('arrival_bonus',0.)),maximum,version)

    def compose(self, base_parts, new_connected_cells, resolution, *, switched, wait_abandonments, new_arrivals=0):
        if (isinstance(new_connected_cells, bool) or int(new_connected_cells) != new_connected_cells or
                new_connected_cells < 0 or not math.isfinite(resolution) or resolution <= 0 or
                wait_abandonments not in (0, 1) or bool(switched) and wait_abandonments):
            raise ValueError('invalid measured progress or abandonment accounting')
        if type(new_arrivals) is not int or not 0<=new_arrivals<=self.max_arrivals_per_episode:
            raise ValueError('invalid arrival count')
        parts = dict(base_parts)
        parts['target_switch'] = -self.voluntary_abandon_cost * int(switched)
        parts['voluntary_wait_abandonment'] = -self.voluntary_abandon_cost * wait_abandonments
        parts['connected_progress'] = self.connected_weight_per_m3 * new_connected_cells * resolution ** 3
        if self.version==ARRIVAL_VERSION:parts['candidate_arrival']=self.arrival_bonus*new_arrivals
        return sum(parts.values()), parts


class ArrivalLedger:
    """One fixed bonus per spatial map cell per episode, independent of yaw/ID.

    Initial cell and repeated targets cannot earn rewards. The episode cap
    bounds this auxiliary signal; callers must independently verify arrival.
    """
    def __init__(self,initial_cell,maximum):
        self.initial_cell=tuple(initial_cell)
        self.visited={self.initial_cell};self.goals=set();self.maximum=maximum;self.count=0

    def record(self,goal_index,target_cell):
        if goal_index in self.goals:return None
        self.goals.add(goal_index);cell=tuple(target_cell)
        reason=('INITIAL_CELL' if cell==self.initial_cell else
                'REPEATED_CELL' if cell in self.visited else
                'EPISODE_CAP' if self.count>=self.maximum else 'FIRST_ARRIVAL')
        self.visited.add(cell);credited=reason=='FIRST_ARRIVAL';self.count+=int(credited)
        return dict(goal_index=goal_index,target_cell=list(cell),credited=credited,reason=reason,
                    episode_credited_arrivals=self.count)
