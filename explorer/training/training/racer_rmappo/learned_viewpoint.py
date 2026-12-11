"""Student-owned observation poses and the deployment-safe observation contract.

This module has no planner/teacher import. A pose is an action selected by the
actor, never a rule-generated actor input. Normalized pose actions are body dx,
body dy, absolute flight-band z and relative yaw, followed by a held world pose.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .isaac_single_env import quaternion_yaw_wxyz

ARCHITECTURE = 'student_viewpoint_velocity_v1'


def is_student_policy(cfg):
    return cfg.get('policy', {}).get('architecture') == ARCHITECTURE


def validate_student_policy(cfg):
    if cfg.get('policy', {}).get('architecture') not in (None, ARCHITECTURE):
        raise ValueError('unknown exploration actor architecture')
    if not is_student_policy(cfg):
        return
    s = cfg['student_viewpoint']
    if cfg['mapping']['reference_mode'] != 'learned_viewpoint_pose_v1':
        raise ValueError('student policy requires learned, not expert, runtime poses')
    if cfg.get('training_teacher', {}).get('enabled', False):
        raise ValueError('student pose supervision cannot enable expert velocity labels')
    if cfg['policy']['action_fields'] != ['body_vx', 'body_vy', 'world_vz', 'yaw_rate',
                                         'goal_body_dx', 'goal_body_dy', 'goal_z', 'goal_relative_yaw']:
        raise ValueError('student joint action must contain four velocities and four pose coordinates')
    hz, goal_hz = float(cfg['timing']['policy_hz']), float(s['decision_hz'])
    if not 0 < goal_hz <= hz or not math.isclose(hz / goal_hz, round(hz / goal_hz)):
        raise ValueError('goal decision_hz must divide the policy frequency')
    if not math.isfinite(float(s['horizontal_range_m'])) or not 0 < s['horizontal_range_m'] <= 20:
        raise ValueError('student horizontal goal range must be in (0,20] m')
    shape = s['global_shape_zyx']
    if len(shape) != 3 or any(type(v) is not int or v < 2 for v in shape):
        raise ValueError('student global map needs three useful dimensions')
    if not -5 <= float(s['initial_goal_log_std']) <= 0:
        raise ValueError('invalid initial goal exploration scale')
    if type(s['teacher']['enabled']) is not bool:
        raise ValueError('pose teacher enabled must be boolean')
    for key in ('initial_weight', 'final_weight'):
        if not math.isfinite(float(s['teacher'][key])) or float(s['teacher'][key]) < 0:
            raise ValueError('pose supervision weights must be finite and nonnegative')
    if int(s['teacher']['decay_transitions']) < 1:
        raise ValueError('pose supervision decay must be positive')
    if not math.isfinite(float(s['invalid_goal_penalty'])) or s['invalid_goal_penalty'] < 0:
        raise ValueError('invalid goal penalty must be finite and nonnegative')
    if s.get('goal_schedule_version') == 'committed_pose_v3':
        minimum, maximum = float(s['minimum_hold_s']), float(s['maximum_hold_s'])
        if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum <= maximum):
            raise ValueError('invalid goal commitment times')
        for key in ('reached_distance_m','reached_yaw_rad'):
            if not math.isfinite(float(s[key])) or s[key] <= 0:
                raise ValueError('invalid goal arrival tolerance')
    # Paying distance to a target chosen by this same actor would invite easy,
    # short-goal reward farming. The task reward remains real exploration.
    potential = cfg['reward']['potential']
    if any(float(potential[k]) for k in ('distance_weight', 'reference_yaw_weight', 'reference_height_weight')):
        raise ValueError('student-owned goal distance/yaw/height must not pay task rewards')
    if any(float(cfg['reward'][k]) for k in ('reference_yaw_action_weight', 'reference_forward_action_weight')):
        raise ValueError('student velocity actions must not imitate a rule velocity')
    if cfg['observation'].get('critic_state_version') != 'normalized_position_v2':
        raise ValueError('student policy requires normalized critic state')


def wrap_yaw(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def decode_pose(action, pose, lower, upper, horizontal_range):
    """Decode a sampled pose action; only physical scene boundaries clamp it."""
    action = action.clamp(-1, 1)
    yaw = pose[..., 3]
    dx, dy = action[..., 0] * horizontal_range, action[..., 1] * horizontal_range
    xy = pose[..., :2] + torch.stack((torch.cos(yaw)*dx-torch.sin(yaw)*dy,
                                     torch.sin(yaw)*dx+torch.cos(yaw)*dy), -1)
    xy = torch.maximum(torch.minimum(xy, upper[:2]), lower[:2])
    z = lower[2] + (action[..., 2] + 1) * .5 * (upper[2]-lower[2])
    position = torch.cat((xy, z[..., None]), -1)
    return position, wrap_yaw(yaw + action[..., 3] * math.pi)


def encode_pose(position, goal_yaw, pose, lower, upper, horizontal_range):
    delta = position[..., :2] - pose[..., :2]
    yaw = pose[..., 3]
    body = torch.stack((torch.cos(yaw)*delta[..., 0]+torch.sin(yaw)*delta[..., 1],
                       -torch.sin(yaw)*delta[..., 0]+torch.cos(yaw)*delta[..., 1]), -1)
    z = 2*(position[..., 2]-lower[2])/(upper[2]-lower[2])-1
    target = torch.cat((body/horizontal_range, z[..., None],
                        (wrap_yaw(goal_yaw-yaw)/math.pi)[..., None]), -1)
    valid = torch.isfinite(target) & (target.abs() <= 1+1.e-5)
    return target.clamp(-1, 1), valid


def goal_features(position, goal_yaw, pose, horizontal_range):
    delta = position-pose[..., :3]
    yaw = pose[..., 3]
    body = torch.stack((torch.cos(yaw)*delta[..., 0]+torch.sin(yaw)*delta[..., 1],
                       -torch.sin(yaw)*delta[..., 0]+torch.cos(yaw)*delta[..., 1]), -1)
    error = wrap_yaw(goal_yaw-yaw)
    return torch.cat((body/horizontal_range, delta[..., 2:3]/5,
                      torch.sin(error)[..., None], torch.cos(error)[..., None]), -1)


class LearnedViewpointReference:
    """Held goals set exclusively by the actor. update() never chooses a goal."""
    def __init__(self, mapper, settings, *, policy_hz, flight_bounds):
        self.mapper, self.device = mapper, mapper.device
        self.worlds, self.agents = mapper.worlds, mapper.agents
        self.settings, self.hz = settings, float(policy_hz)
        self.interval = round(self.hz/float(settings['decision_hz']))
        self.reference_lower, self.reference_upper = flight_bounds
        self.cfg = dict(reached_distance_m=.75)
        shape = (self.worlds, self.agents)
        self.positions = torch.zeros(*shape, 3, device=self.device)
        self.yaws = torch.zeros(shape, device=self.device)
        self.valid = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.motion_valid = self.valid
        self.initialized = torch.zeros_like(self.valid)
        self.expected_gain = torch.zeros(shape, device=self.device)
        self.accumulated_volume = torch.zeros(shape, device=self.device)
        self.generation = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.selected_steps = torch.zeros_like(self.generation)
        self.cleanup = None

    def reset_indices(self, ids):
        for name in ('positions', 'yaws', 'valid', 'initialized', 'expected_gain',
                     'accumulated_volume', 'generation', 'selected_steps'):
            getattr(self, name)[ids] = 0

    def update(self, states, active_regions, steps, *, world_mask=None):
        mask = ~self.initialized
        if world_mask is not None:
            mask = mask & world_mask[:, None]
        self.positions[mask] = states[..., :3][mask]
        self.yaws[mask] = quaternion_yaw_wxyz(states[..., 3:7])[mask]
        self.initialized[mask] = True
        # Cleanup assigns an AREA, not a waypoint. Progress is actual movement
        # toward that area or actual unknown-volume reduction by its manager.
        if self.cleanup is not None:
            for w, a in torch.nonzero(self.cleanup.active, as_tuple=False).tolist():
                if world_mask is not None and not bool(world_mask[w]):
                    continue
                box, pos = self.cleanup.job_bounds[w, a], states[w, a, :2]
                d = torch.maximum(torch.maximum(box[:2]-pos, pos-box[3:5]), torch.zeros_like(pos)).norm()
                self.cleanup.note_route(w, a, float(d), int(steps[w]), observing=float(d) < 1.)
        return bool(mask.any())

    def due(self, steps, states=None):
        cadence = (steps[:, None] % self.interval == 0).expand_as(self.valid)
        if self.settings.get('goal_schedule_version') != 'committed_pose_v3':
            return cadence | ~self.valid
        if states is None:
            raise ValueError('committed goal schedule requires pre-action states')
        age = (steps[:,None]-self.selected_steps)/self.hz
        distance = torch.linalg.vector_norm(self.positions-states[...,:3],dim=-1)
        yaw_error = wrap_yaw(self.yaws-quaternion_yaw_wxyz(states[...,3:7])).abs()
        arrived = (distance <= self.settings['reached_distance_m']) & (yaw_error <= self.settings['reached_yaw_rad'])
        index, inside = self.mapper._linear_cells(self.positions)
        occupied = self.mapper.state.flatten(1).gather(1,index.clamp(0,self.mapper.volume-1)) == 1
        # Unknown is not a newly detected obstacle: it must not defeat the
        # commitment timer every 100 ms. Runtime never consults truth geometry.
        invalid = ~inside | occupied
        mature = (age >= self.settings['minimum_hold_s']) & arrived
        expired = age >= self.settings['maximum_hold_s']
        return cadence & (~self.valid | invalid | mature | expired)

    def accept(self, actions, states, steps, *, mask):
        pose = torch.cat((states[..., :3], quaternion_yaw_wxyz(states[..., 3:7])[..., None]), -1)
        position, yaw = decode_pose(actions, pose, self.reference_lower, self.reference_upper,
                                    self.settings['horizontal_range_m'])
        self.positions[mask], self.yaws[mask] = position[mask], yaw[mask]
        self.valid[mask] = True
        self.generation[mask] += 1
        self.selected_steps[mask] = steps[:, None].expand_as(mask)[mask]
        self.accumulated_volume[mask] = 0


def observed_global_features(mapper, scheduler, shape, cleanup=None):
    """Measured map, responsibility masks and area-task mask; no scene truth."""
    frontier = mapper.frontier_mask()
    channels = torch.stack(((mapper.state == -1).float(), (mapper.state == 0).float(),
                            (mapper.state == 1).float(), frontier.float()), 1)
    common = F.adaptive_avg_pool3d(channels, shape)
    ids = mapper.region_ids[0]
    active = ids[None, None] == scheduler.active_region[..., None, None]
    home = ids[None, None] == scheduler.home_region[..., None, None]
    masks = []
    for value in (active, home):
        xy = F.adaptive_avg_pool2d(value.float().flatten(0, 1)[:, None], shape[1:])
        masks.append(xy.reshape(mapper.worlds, mapper.agents, 1, 1, *shape[1:]).expand(-1, -1, -1, shape[0], -1, -1))
    job = torch.zeros(mapper.worlds, mapper.agents, 1, *shape, device=mapper.device)
    if cleanup is not None:
        footprint = (cleanup.labels[:, None] == cleanup.assignment[..., None, None]) & cleanup.active[..., None, None]
        xy = F.adaptive_avg_pool2d(footprint.float().flatten(0, 1)[:, None], shape[1:])
        job = xy.reshape(mapper.worlds, mapper.agents, 1, 1, *shape[1:]).expand(-1, -1, -1, shape[0], -1, -1)
    return torch.cat((common[:, None].expand(-1, mapper.agents, -1, -1, -1, -1), *masks, job), 2)


def pose_supervision_weight(settings, transitions):
    if not settings['enabled']:
        return 0.
    fraction = min(1., max(0., float(transitions)/settings['decay_transitions']))
    return settings['initial_weight']*(1-fraction) + settings['final_weight']*fraction


def pose_supervision_loss(prediction, target, mask):
    """Supervise POSE coordinates, never velocity actions; yaw is circular."""
    if prediction.shape != target.shape or target.shape != mask.shape or target.shape[-1] != 4:
        raise ValueError('pose supervision requires matching four-coordinate tensors')
    target = target.detach()
    if not torch.isfinite(target[mask]).all():
        raise ValueError('nonfinite confident pose label')
    target = torch.where(mask, target, prediction.detach())
    xyz = F.smooth_l1_loss(prediction[..., :3], target[..., :3], reduction='none')
    yaw = (1-torch.cos(math.pi*(prediction[..., 3]-target[..., 3])))[..., None]
    loss = torch.cat((xyz, yaw), -1)*mask
    return loss.sum()/mask.sum().clamp_min(1)
