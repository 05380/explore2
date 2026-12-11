"""Episode-local evidence about hypothetical views that produced no measurement.

This changes utility features only, never occupancy, action masks or certificates.
An unresolved ray is not proof of free space or permanent unobservability. Its
utility is softly discounted only from similar positions and headings; a new
vantage keeps its opportunity. This is a diagnostic rule, not a learned model.
"""
from dataclasses import dataclass
import math
from .exploration_mapping import UNKNOWN


@dataclass(frozen=True)
class ViewAttempt:
    episode_id: str
    map_revision: int
    position_m: tuple
    yaw_rad: float
    cells: frozenset


class ObservationMemory:
    def __init__(self, snapshot, position_sigma_m=1., yaw_sigma_rad=.6,
                 repeat_discount=.25, minimum_weight=.05):
        if (not all(math.isfinite(v) for v in
                    (position_sigma_m, yaw_sigma_rad, repeat_discount, minimum_weight))
                or min(position_sigma_m, yaw_sigma_rad)<=0
                or not 0<minimum_weight<=repeat_discount<1):
            raise ValueError('invalid observation memory parameters')
        self.episode_id, self.spec = snapshot.episode_id, snapshot.spec
        self.position_sigma_m, self.yaw_sigma_rad = position_sigma_m, yaw_sigma_rad
        self.repeat_discount, self.minimum_weight = repeat_discount, minimum_weight
        self.revision = snapshot.revision
        self.records = []

    def _validate(self, snapshot):
        if snapshot.episode_id != self.episode_id or snapshot.spec != self.spec:
            raise ValueError('observation memory episode/map identity mismatch')
        if snapshot.revision < self.revision:
            raise ValueError('stale observation memory snapshot')

    def begin(self, snapshot, pose, cells):
        self._validate(snapshot)
        cells = frozenset(cells)
        if any(not snapshot.spec.contains(c) or snapshot.state[c] != UNKNOWN for c in cells):
            raise ValueError('view prediction must contain currently unknown cells only')
        return ViewAttempt(self.episode_id, snapshot.revision, tuple(pose.position_m), pose.yaw_rad, cells)

    def finish(self, attempt, snapshot, time_s, measured_new_sensor_voxels):
        self._validate(snapshot)
        if (attempt.episode_id != self.episode_id or snapshot.revision <= attempt.map_revision
                or any(r['attempt'] is attempt for r in self.records)):
            raise ValueError('view outcome needs a fresh frame and an unused episode-local attempt')
        unresolved = frozenset(c for c in attempt.cells if snapshot.state[c] == UNKNOWN)
        self.records.append(dict(attempt=attempt, unresolved=unresolved))
        self.revision = snapshot.revision
        return dict(time_s=time_s, position_m=attempt.position_m, yaw_rad=attempt.yaw_rad,
            prediction_map_revision=attempt.map_revision, outcome_map_revision=snapshot.revision,
            predicted_cells=len(attempt.cells), resolved_predicted_cells=len(attempt.cells-unresolved),
            unresolved_predicted_cells=len(unresolved),
            measured_new_sensor_voxels_during_execution=measured_new_sensor_voxels,
            # Exact cells make the attribution reproducible without hidden geometry.
            unresolved_indices=sorted(unresolved))

    def weights(self, snapshot, pose, cells):
        self._validate(snapshot)
        evidence = dict.fromkeys(cells, 0.)
        for record in self.records:
            old = record['attempt']
            distance = math.dist(pose.position_m, old.position_m)/self.position_sigma_m
            angle = abs(math.atan2(math.sin(pose.yaw_rad-old.yaw_rad),
                                   math.cos(pose.yaw_rad-old.yaw_rad)))/self.yaw_sigma_rad
            # Outside this local region, an observation remains a new opportunity.
            if distance>3 or angle>3:
                continue
            similarity = math.exp(-.5*(distance*distance+angle*angle))
            for cell in evidence.keys() & record['unresolved']:
                evidence[cell] += similarity
        return {cell: max(self.minimum_weight,self.repeat_discount**count)
                for cell,count in evidence.items()}
