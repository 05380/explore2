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
        target = torch.zeros(*due.shape, 4, device=backend.device)
        mask = torch.zeros_like(target, dtype=torch.bool)
        if bool(due.any()):
            state = backend.probe.state(local=True)
            worlds = due.any(-1)
            if self.cleanup is not None:
                self.cleanup.update(state, backend.episodes.steps, world_mask=worlds)
            ref.update(state, backend.scheduler.active_region, backend.episodes.steps, world_mask=worlds)
            self.calls += 1
            pose = torch.cat((state[..., :3], quaternion_yaw_wxyz(state[..., 3:7])[..., None]), -1)
            target, representable = encode_pose(ref.positions, ref.yaws, pose,
                backend.flight_lower, backend.flight_upper,
                backend.cfg['student_viewpoint']['horizontal_range_m'])
            motion = getattr(ref, 'motion_valid', ref.valid)
            mask = representable & due[..., None]
            mask[..., :3] &= motion[..., None]
            mask[..., 3] &= ref.initialized
            self.label_calls += int(mask.any(-1).sum())
        # No 'actions', speed, yaw-rate, arrival command, or steering label.
        return dict(teacher_poses=target.detach(), teacher_pose_mask=mask.detach())

    def observe_transition(self, info, done):
        volume = info.get('assigned_new_free_voxels')
        if volume is not None:
            self.reference.accumulated_volume += volume*self.backend.mapper.resolution**3
        ids = torch.nonzero(done, as_tuple=True)[0].tolist()
        if ids:
            self.reset_indices(ids)
