"""Task-aware geometric proposals and an observable transit/exploration phase.

Only received occupancy, assigned task geometry and own telemetry are used.
The proposal quota never selects an action or relaxes the safety mask. The first
protocol has one fixed assignment per episode; assistance transfers need a new
phase/reward protocol before enabling them here.
"""
from dataclasses import replace
from types import MappingProxyType
import math
import numpy as np
from .exploration_planning import ObservationPose, _reachable
from .panoramic_observation import boundary_position_indices
from .candidate_policy import CandidateObservation, CandidateActorCritic
from .outcome_policy import CANDIDATE_DIM, EGO_DIM
from .outcome_env import OutcomeCandidateEnv

SCHEMA = 'exploration_task_navigation_ppo_v4'
VERSION = 'task_navigation_v1'
PHASE_FIELDS = ('arrived_at_assigned_region',)


def validate_config(config):
    if (not isinstance(config, dict) or set(config) != {'version', 'slots', 'max_positions'}
            or config['version'] != VERSION):
        raise ValueError('unknown task navigation protocol')
    if any(type(config[k]) is not int for k in ('slots', 'max_positions')):
        raise ValueError('integer task proposal budgets required')
    if not 4 <= config['slots'] <= 24 or not 1 <= config['max_positions'] <= config['slots'] // 4:
        raise ValueError('invalid task proposal budgets')
    return config


def augment_task_candidates(snapshot, batch, position, safe, grid, assignment, camera,
                            config, *, clearance_m, bounds, local_route_m,
                            continuous_start_recovery=False,reachable=None):
    """Retain safe task entry/interior poses even if nearby frontiers disappeared.

    When the task is distant, follow the known graph toward its reachable cells,
    retaining a local route node. If no task cell is reachable, offer closest
    known-safe approach positions with several headings; unknown is not free.
    Ordinary frontier and panorama choices keep the remaining majority of slots.
    """
    validate_config(config)
    if batch.episode_id != snapshot.episode_id or batch.map_revision != snapshot.revision:
        raise ValueError('candidate snapshot identity mismatch')
    assignment.validate(grid, snapshot.episode_id)
    if grid.spec != snapshot.spec: raise ValueError('task map geometry mismatch')
    if len(batch.slots) <= config['slots']:
        raise ValueError('task quota must leave ordinary pose slots')
    if reachable is None:
        parents, distances = _reachable(snapshot, safe, position,
            start_clearance_m=clearance_m if continuous_start_recovery else None, bounds=bounds)
    else:
        parents,distances=reachable
    task_mask = grid.mask(assignment)
    inside = sorted(c for c in parents if task_mask[c])
    audit = dict(version=VERSION, map_revision=snapshot.revision,
        reachable_task_cells=len(inside), proposed_task_poses=0, proposed_inside_task_poses=0)
    if not parents:
        return batch, audit
    # Prefer actual task cells. For a disconnected task use the closest layer
    # of the observed safe component, without crossing unobserved cells.
    if inside:
        eligible = inside
    else:
        cells = sorted(parents)
        gap = np.array([grid.distance(snapshot.spec.center(c), assignment) for c in cells])
        eligible = [c for c, d in zip(cells, gap) if d <= gap.min() + snapshot.spec.resolution * .5]
    points = np.array([snapshot.spec.center(c) for c in eligible])
    nearest = min(range(len(eligible)), key=lambda i: (distances[eligible[i]], eligible[i]))
    chosen = [nearest]
    for index in boundary_position_indices(points, config['max_positions']):
        if len(chosen) >= config['max_positions']: break
        if index not in chosen: chosen.append(index)
        if len(chosen) >= config['max_positions']: break
    selected_cells = []
    for i in chosen:
        cell = eligible[i]
        while distances[cell] > local_route_m and parents[cell] is not None:
            cell = parents[cell]
        if distances[cell] > local_route_m or cell in selected_cells: continue
        selected_cells.append(cell)
    # Face the task, plus other cardinal views for continued depth fusion.
    ids = list(assignment.task_ids)
    center = ((grid.lower[ids]+grid.upper[ids])*.5).mean(axis=0)
    camera_heading = math.atan2(camera['forward_axis_body'][1], camera['forward_axis_body'][0])
    groups = []
    for cell in selected_cells:
        point = snapshot.spec.center(cell);delta = center-point
        heading = math.atan2(delta[1], delta[0])-camera_heading
        groups.append([ObservationPose('task_'+'_'.join(map(str, (*cell, k))), tuple(point),
            math.atan2(math.sin(heading+k*math.pi/2), math.cos(heading+k*math.pi/2)),
            distances[cell], 'task_view' if task_mask[cell] else 'task_route_node', cell)
            for k in range(4)])
    selected = [group[k] for k in range(4) for group in groups][:config['slots']]
    if not selected: return batch, audit
    def key(p): return (*p.position_m, round(p.yaw_rad, 8))
    keys = {key(p) for p in selected}
    ordinary = [p for p in batch.slots if p is not None and key(p) not in keys]
    # Preserve the old generator's relative order and avoid duplicating poses.
    ordinary = ordinary[:len(batch.slots)-len(selected)]
    slots = tuple(ordinary+selected)+(None,)*(len(batch.slots)-len(ordinary)-len(selected))
    audit.update(proposed_task_poses=len(selected),
        proposed_inside_task_poses=sum(grid.point_inside(p.position_m, assignment) for p in selected),
        task_candidate_ids=[p.candidate_id for p in selected])
    return replace(batch, batch_id=batch.batch_id+':task_navigation_v1', slots=slots), audit


def append_task_phase(observation, arrived):
    if observation.tensors['ego'].shape != (EGO_DIM,) or type(arrived) is not bool:
        raise ValueError('v3 observation and explicit task phase required')
    tensors = dict(observation.tensors,
        ego=np.r_[observation.tensors['ego'], float(arrived)].astype(np.float32))
    tensors['ego'].setflags(write=False)
    return CandidateObservation(observation.batch, observation.time_s, MappingProxyType(tensors))


class TaskNavigationActorCritic(CandidateActorCritic):
    def __init__(self, width=64, layers=2):
        super().__init__(width, layers, candidate_dim=CANDIDATE_DIM, ego_dim=EGO_DIM+len(PHASE_FIELDS),
                         map_channels=6, task_channels=4)
        self.policy_schema = SCHEMA


class TaskNavigationEnv(OutcomeCandidateEnv):
    def __init__(self, probe, task, mapper, capture, limits, **kwargs):
        self.navigation_config = validate_config(task['task_navigation'])
        self.residual_config = task.get('residual_views')
        if self.residual_config is not None:
            from .residual_views import validate_config as validate_residual
            validate_residual(self.residual_config)
            if task['sensor']['pixel_stride']!=self.residual_config['fusion_stride']:
                raise ValueError('residual prediction and actual depth fusion grids must match')
        if task['region_tasks'].get('diagnostic_eval_transfer'):
            raise ValueError('task navigation v1 requires a fixed assignment per episode')
        kwargs['report']['task_navigation_observations'] = []
        kwargs['report']['task_arrivals'] = []
        super().__init__(probe, task, mapper, capture, limits, **kwargs)

    def reset(self,initial=False):
        super().reset(initial)
        passed=self.navigation_arrived is False
        self.report['reset_audits'][-1]['checks']['navigation_arrival_cleared']=passed
        self.report['reset_audits'][-1]['passed']&=passed
        if not passed:raise RuntimeError('task navigation reset isolation failed')

    def set_assignment(self, assignment, name='external'):
        if getattr(self, 'assignment', None) is not None:
            raise ValueError('task navigation v1 requires a fixed assignment per episode')
        super().set_assignment(assignment, name)
        self.navigation_arrived = False

    def _augment_candidates(self, snapshot, batch, features):
        batch, audit = augment_task_candidates(snapshot, batch, self.state['position_m'], self.safe,
            self.grid, self.assignment, self.camera, self.navigation_config, clearance_m=self.clearance,
            bounds=self.bounds, local_route_m=self.pc['local_route_m'],
            continuous_start_recovery=self.continuous_start_recovery,
            reachable=(self.planning_workspace.parents,self.planning_workspace.distances))
        if self.residual_config is not None:
            from .residual_views import augment_residual_views
            options={k:v for k,v in self.residual_config.items() if k!='version'}
            batch,features,residual_audit=augment_residual_views(snapshot,batch,features,
                self.grid.mask(self.assignment),self.state['position_m'],self.safe,self.camera,
                clearance_m=self.clearance,bounds=self.bounds,local_route_m=self.pc['local_route_m'],
                continuous_start_recovery=self.continuous_start_recovery,
                reachable=(self.planning_workspace.parents,self.planning_workspace.distances),
                view_cache=self._view_cache,**options)
            audit['residual_proposals']=residual_audit
        self._navigation_proposal = audit
        return batch, features

    def _view_retry_context(self):
        context=super()._view_retry_context()
        context['arrived_at_task']=self.navigation_arrived
        return context

    def _encode_observation(self, snapshot, batch, features, elapsed, allow_new):
        base = super()._encode_observation(snapshot, batch, features, elapsed, allow_new)
        result = append_task_phase(base, self.navigation_arrived)
        self.report['task_navigation_observations'].append(dict(self._navigation_proposal,
            episode_id=snapshot.episode_id, time_s=self.now, batch_id=result.batch.batch_id,
            arrived=self.navigation_arrived,
            valid_inside_task_poses=int(np.sum(result.tensors['action_mask'][:-2] &
                                              (result.tensors['candidates'][:, 14] > 0)))))
        return result

    def _on_pose_reached(self):
        super()._on_pose_reached()
        if (not self.navigation_arrived and self.grid.point_inside(self.active.position_m, self.assignment)
                and self.grid.point_inside(self.state['position_m'], self.assignment)):
            self.navigation_arrived = True
            self.report['task_arrivals'].append(dict(episode_id=self.mapper.episode_id,
                assignment_version=self.assignment.version, goal_index=self.goal_index,
                time_s=self.now, map_revision=self.mapper.revision,
                actual_position_m=list(self.state['position_m']), target_position_m=list(self.active.position_m)))


def select_task_navigation_rule(observation, cruise_speed=1.5, yaw_rate=1.):
    """Diagnostic/teacher policy using the SAME choices and visible task phase.

    PPO never calls this at execution. In transit, first select a reachable
    interior view; otherwise use the measured-feedback information baseline.
    After arrival, prioritize useful regional observations, retaining outside
    support choices when their regional gain is higher.
    """
    from .region_benchmark import select_region_feedback_rule
    action, selection = select_region_feedback_rule(observation, cruise_speed, yaw_rate)
    if observation.tensors['ego'].shape not in ((EGO_DIM+len(PHASE_FIELDS),),(EGO_DIM+len(PHASE_FIELDS)+2,)):
        raise ValueError('task navigation v4 observation required')
    if not selection['ranking']: return action, selection
    tokens = observation.tensors['candidates']
    arrived = bool(observation.tensors['ego'][EGO_DIM])
    ranking = [dict(row) for row in selection['ranking']]
    if not arrived:
        inside = [row for row in ranking if tokens[row['index'], 14] > 0]
        if inside:
            # Shortest safe entry first; heading utility breaks equal distances.
            inside.sort(key=lambda row: (float(tokens[row['index'], 5]), -row['score'], row['candidate_id']))
            return inside[0]['index'], dict(reason='TRANSIT_REACHABLE_TASK_ENTRY', ranking=inside)
        return action, dict(selection, reason='TRANSIT_OBSERVE_CONNECTIVITY')
    for row in ranking:
        t = tokens[row['index']]
        gain = 64*(float(t[17])+.02*float(t[6]))
        row['score'] = ((gain+.2*max(float(t[7]), 0.))/row['duration_proxy_s'] *
                        row['measured_outcome_factor'] * (.2 if row['recent_repeat_discount'] else 1.))
    ranking.sort(key=lambda row: (-row['score'], row['candidate_id']))
    return ranking[0]['index'], dict(reason='EXPLORE_ASSIGNED_INFORMATION', ranking=ranking)
