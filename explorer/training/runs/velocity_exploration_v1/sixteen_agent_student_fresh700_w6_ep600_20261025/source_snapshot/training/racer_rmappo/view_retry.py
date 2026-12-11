"""Optional measured retry cooldown; an availability mask, never a safety proof.

V1 suppresses a recently failed settled observation. V2 also suppresses a task
view after two recent settled visits produced neither a new sensor voxel nor a
new connected free cell and the current candidate predicts no regional gain.
The actor chooses from the remaining poses and CONTINUE/WAIT. No geometry,
reward, tokens or target ranking changes; a new episode has empty records and
every cooldown expires on the physics clock.
"""
from dataclasses import dataclass
from types import MappingProxyType
import math
from .candidate_policy import CandidateObservation


@dataclass(frozen=True)
class ViewRetryCooldown:
    version: str = 'failed_view_cooldown_v1'
    cooldown_s: float = 30.
    position_radius_m: float = .25
    yaw_radius_rad: float = .2
    repeat_count: int = 2
    lookback_s: float = 30.

    def __post_init__(self):
        if self.version not in ('failed_view_cooldown_v1', 'repeated_zero_progress_cooldown_v2'):
            raise ValueError('unsupported view retry version')
        for name, maximum in (('cooldown_s', 120.), ('position_radius_m', .6),
                              ('yaw_radius_rad', .4), ('lookback_s', 120.)):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError('invalid view retry ' + name)
        if type(self.repeat_count) is not int or not 2 <= self.repeat_count <= 5:
            raise ValueError('invalid view retry repeat_count')

    @classmethod
    def from_config(cls, config):
        return None if config is None else cls(**config)

    def apply(self, observation, records, *, arrived_at_task=False, task_completion_fraction=0.):
        if type(arrived_at_task) is not bool:
            raise ValueError('arrived_at_task must be boolean')
        if (isinstance(task_completion_fraction, bool) or
                not isinstance(task_completion_fraction, (float, int)) or
                not math.isfinite(task_completion_fraction) or
                not 0 <= task_completion_fraction <= 1):
            raise ValueError('invalid task completion fraction')
        for record in records:
            if (record['episode_id'] != observation.batch.episode_id
                    or record['time_s'] > observation.time_s + 1e-8
                    or record['map_revision'] > observation.batch.map_revision):
                raise ValueError('noncausal or cross-episode retry record')
        before = observation.tensors['action_mask']
        mask = before.copy()
        blocked = []
        for index, pose in enumerate(observation.batch.slots):
            if pose is None or not before[index]:
                continue
            matching = [(i, r) for i, r in enumerate(records)
                if math.dist(r['position_m'], pose.position_m) < self.position_radius_m
                and abs(math.atan2(math.sin(r['yaw_rad'] - pose.yaw_rad),
                                   math.cos(r['yaw_rad'] - pose.yaw_rad))) < self.yaw_radius_rad]
            if not matching:
                continue
            matching.sort(key=lambda pair: (pair[1]['time_s'], pair[0]))
            source, record = matching[-1]
            reason = record['outcome']
            failed = (reason in ('NO_VALID_DEPTH', 'NO_MAP_UPDATE') and record['settled_frames'] >= 3
                and observation.time_s - record['time_s'] < self.cooldown_s
                and (reason != 'NO_VALID_DEPTH' or record['settled_valid_rays'] == 0))
            if failed:
                mask[index] = False
                blocked.append(dict(index=index, candidate_id=pose.candidate_id, record_index=source,
                    outcome=reason, retry_after_time_s=record['time_s'] + self.cooldown_s))
                continue
            repeated = []
            if (self.version == 'repeated_zero_progress_cooldown_v2' and arrived_at_task
                    and task_completion_fraction < 1. and pose.source == 'task_view'
                    and float(observation.tensors['candidates'][index, 17]) <= 0.):
                recent = [pair for pair in matching
                    if 0 <= observation.time_s - pair[1]['time_s'] < self.lookback_s]
                repeated = [pair for pair in recent if pair[1]['outcome'] == 'OBSERVED'
                    and pair[1]['settled_frames'] > 0 and pair[1]['new_sensor_voxels'] == 0
                    and pair[1]['newly_connected_cells'] == 0]
            if len(repeated) < self.repeat_count:
                continue
            repeated = repeated[-self.repeat_count:]
            mask[index] = False
            blocked.append(dict(index=index, candidate_id=pose.candidate_id,
                record_indices=[pair[0] for pair in repeated], outcome='REPEATED_ZERO_PROGRESS',
                retry_after_time_s=repeated[-1][1]['time_s'] + self.cooldown_s))
        mask.setflags(write=False)
        result = CandidateObservation(observation.batch, observation.time_s,
            MappingProxyType(dict(observation.tensors, action_mask=mask)))
        audit = dict(version=self.version, before_action_mask=before.tolist(), blocked=blocked,
            context=dict(arrived_at_task=arrived_at_task,
                task_completion_fraction=float(task_completion_fraction)),
            valid_pose_actions_before=int(before[:-2].sum()), valid_pose_actions_after=int(mask[:-2].sum()))
        return result, audit
