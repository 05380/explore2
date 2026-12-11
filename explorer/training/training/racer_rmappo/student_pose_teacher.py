"""TRAINING ONLY: measured-map expert POSE labels, without expert velocities."""
import torch

from .learned_viewpoint import encode_pose
from .isaac_single_env import quaternion_yaw_wxyz


class StudentPoseTeacher:
    def __init__(self, backend):
        # Kept inside the training-only constructor: deployment never constructs
        # a rule viewpoint provider, even if a checkpoint stores this config.
        from .observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3
        from .large_patch_cleanup import LargePatchCleanup, cleanup_settings
        self.backend = backend
        self.calls, self.label_calls = 0, 0
        self.label_counts = {name: torch.zeros(backend.mapper.agents,device=backend.device,dtype=torch.long)
            for name in ('opportunities','sensor_pending','no_motion','unrepresentable',
                         'valid_xyz','valid_yaw','valid_viewpoint','valid_transfer')}
        self.reference = ObservedViewpointReferenceV3(backend.mapper, backend.cfg['vehicle'],
            policy_hz=backend.cfg['timing']['policy_hz'],
            settings=backend.cfg['mapping'].get('viewpoint_reference'),
            flight_bounds=(backend.flight_lower, backend.flight_upper))
        self.cleanup = None
        settings = cleanup_settings(backend.cfg['mapping'])
        if settings['enabled']:
            # Expert bookkeeping cannot mutate the runtime student's task jobs.
            self.cleanup = LargePatchCleanup(backend.mapper, settings,
                                             policy_hz=backend.cfg['timing']['policy_hz'])
            self.reference.cleanup = self.cleanup

    def reset_indices(self, ids):
        self.reference.reset_indices(ids)
        if self.cleanup is not None:
            self.cleanup.reset_indices(ids)

    def labels(self, observation):
        backend, ref = self.backend, self.reference
        due = observation['goal_due']
        lidar = getattr(backend.mapper,'is_lidar',False)
        ready = torch.ones_like(due)
        if lidar:
            ready = backend.history.ready[:,None].expand_as(due)
        eligible = due & ready
        self.label_counts['opportunities'] += due.sum(0)
        self.label_counts['sensor_pending'] += (due & ~ready).sum(0)
        target = torch.zeros(*due.shape, 4, device=backend.device)
        mask = torch.zeros_like(target, dtype=torch.bool)
        if bool(eligible.any()):
            state = backend.probe.state(local=True)
            worlds = eligible.any(-1)
            if self.cleanup is not None:
                self.cleanup.update(state, backend.episodes.steps, world_mask=worlds)
            ref.update(state, backend.scheduler.active_region, backend.episodes.steps, world_mask=worlds)
            self.calls += 1
            pose = torch.cat((state[..., :3], quaternion_yaw_wxyz(state[..., 3:7])[..., None]), -1)
            target, representable = encode_pose(ref.positions, ref.yaws, pose,
                backend.flight_lower, backend.flight_upper,
                backend.cfg['student_viewpoint']['horizontal_range_m'])
            motion = getattr(ref, 'motion_valid', ref.valid)
            mask = representable & eligible[..., None]
            mask[..., :3] &= motion[..., None]
            mask[..., 3] &= ref.initialized
            if lidar:
                # A missing feasible viewpoint is not evidence that a 360-degree
                # lidar needs the camera teacher's fixed 90-degree search turn.
                # Keep yaw labels for genuine viewpoints/transfers only.
                mask[..., 3] &= motion
                # A goal must be representable as a whole, not clipped xyz
                # coordinates with a yaw label for an unreachable target.
                mask &= representable.all(-1)[...,None]
            full_pose = representable.all(-1)
            self.label_counts['no_motion'] += (eligible & ~motion).sum(0)
            self.label_counts['unrepresentable'] += (eligible & motion & ~full_pose).sum(0)
            self.label_counts['valid_xyz'] += mask[...,:3].all(-1).sum(0)
            self.label_counts['valid_yaw'] += mask[...,3].sum(0)
            self.label_counts['valid_viewpoint'] += (mask[...,:3].all(-1) & ref.valid).sum(0)
            self.label_counts['valid_transfer'] += (mask[...,:3].all(-1) & ~ref.valid).sum(0)
            self.label_calls += int(mask.any(-1).sum())
        # No 'actions', speed, yaw-rate, arrival command, or steering label.
        return dict(teacher_poses=target.detach(), teacher_pose_mask=mask.detach())

    def diagnostic_snapshot(self):
        # Cumulative counters survive episode resets; rollout deltas use the
        # Actual gated goal opportunities, not all 50 Hz motor steps.
        return {key:value.clone() for key,value in self.label_counts.items()}

    def diagnostics_since(self, before):
        counts = {key:value-before[key] for key,value in self.label_counts.items()}
        opportunities = counts['opportunities']
        result = {'teacher/pose_opportunities':float(opportunities.sum())}
        for key,value in counts.items():
            if key != 'opportunities':
                result['teacher/pose_'+key+'_fraction'] = float(value.sum()/opportunities.sum().clamp_min(1))
            for agent in range(len(opportunities)):
                name = 'opportunities' if key == 'opportunities' else key+'_fraction'
                number = value[agent] if key == 'opportunities' else value[agent]/opportunities[agent].clamp_min(1)
                result[f'teacher/agent_{agent}/pose_{name}'] = float(number)
        return result

    def observe_transition(self, info, done):
        volume = info.get('assigned_new_free_voxels')
        if volume is not None:
            self.reference.accumulated_volume += volume*self.backend.mapper.resolution**3
        ids = torch.nonzero(done, as_tuple=True)[0].tolist()
        if ids:
            self.reset_indices(ids)
