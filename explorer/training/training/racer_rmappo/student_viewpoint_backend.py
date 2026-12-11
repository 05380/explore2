"""Isaac student runtime: learned held poses, optional training-only pose teacher."""
import torch

from .velocity_isaac_backend import VelocityExplorationIsaacBackend
from .isaac_single_env import quaternion_yaw_wxyz
from .learned_viewpoint import (LearnedViewpointReference, observed_global_features,
                               goal_features, validate_student_policy)


class StudentViewpointIsaacBackend(VelocityExplorationIsaacBackend):
    def __init__(self, experiment, isaac, layout, vehicle_limits, *, num_worlds=4, training=False):
        validate_student_policy(experiment)
        settings = experiment['student_viewpoint']
        self.training_mode = bool(training)
        self.pose_teacher = None
        self._global_cache = None
        self._global_cache_key = None
        self._global_regions = None
        factory = lambda mapper, bounds: LearnedViewpointReference(mapper, settings,
            policy_hz=experiment['timing']['policy_hz'], flight_bounds=bounds)
        super().__init__(experiment, isaac, layout, vehicle_limits, num_worlds=num_worlds,
                         reference_factory=factory)
        if training and settings['teacher']['enabled']:
            from .student_pose_teacher import StudentPoseTeacher
            self.pose_teacher = StudentPoseTeacher(self)

    def reset(self):
        self._global_cache = None
        self._global_cache_key = None
        if self.pose_teacher is not None:
            self.pose_teacher.reset_indices(list(range(self.num_worlds)))
        return super().reset()

    def _capture(self, *, fuse, world_mask=None):
        result = super()._capture(fuse=fuse, world_mask=world_mask)
        if fuse or self._lidar_map_changed:
            # Includes selective reset fusion at the same control step. A
            # normal non-fusion control step reuses the measured overview.
            self._global_cache_key = None
        return result

    def _build(self, state):
        observation, critic, potential, metrics = super()._build(state)
        ref, settings = self.viewpoint_reference, self.cfg['student_viewpoint']
        pose = torch.cat((state[..., :3], quaternion_yaw_wxyz(state[..., 3:7])[..., None]), -1)
        # Recompute at the sensor-fusion cadence. A reset invalidates this cache
        # even when the global control step is unchanged.
        cadence = round(self.cfg['timing']['policy_hz']/self.cfg['timing']['map_fusion_hz'])
        key = self.control_steps//cadence
        regions_changed = (self._global_regions is None or
                           not torch.equal(self._global_regions, self.scheduler.active_region))
        if key != self._global_cache_key or regions_changed:
            self._global_cache = observed_global_features(self.mapper, self.scheduler,
                tuple(settings['global_shape_zyx']), self.patch_cleanup)
            self._global_cache_key = key
            self._global_regions = self.scheduler.active_region.clone()
        observation.update(observed_global=self._global_cache, policy_pose=pose,
            student_goal=goal_features(ref.positions, ref.yaws, pose, settings['horizontal_range_m']),
            goal_due=ref.due(self.episodes.steps, state),
            goal_lower=self.flight_lower.expand(self.num_worlds, self.num_agents, 3),
            goal_upper=self.flight_upper.expand(self.num_worlds, self.num_agents, 3))
        if self.survivors is not None:
            observation['goal_due'] &= self.survivors.alive
        if settings.get('fusion_version') == 'modality_attention_gru_v3':
            age = (self.episodes.steps[:,None]-ref.selected_steps)/ref.hz
            observation['goal_status'] = torch.stack(((age/settings.get('maximum_hold_s',1.)).clamp(0,2),
                ref.valid.float(), observation['goal_due'].float()),-1)
        if self.training_mode and self.cfg['network'].get('critic_privileged_version') in ('geometry_memory_v3', 'geometry_pedestrians_v4'):
            from .privileged_exploration_critic import privileged_observation
            critic = privileged_observation(self, state, critic)
        return observation, critic, potential, metrics

    def pose_supervision(self, observation):
        if not self.training_mode:
            raise RuntimeError('pose expert cannot be queried in evaluation/deployment')
        if self.pose_teacher is None:
            return {}
        return self.pose_teacher.labels(observation)

    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if action.shape != (self.num_worlds, self.num_agents, 8) or not torch.isfinite(action).all():
            raise ValueError('student policy needs finite [world,agent,8] joint actions')
        state = self.probe.state(local=True)
        ref = self.viewpoint_reference
        due = ref.due(self.episodes.steps, state)
        age_before = (self.episodes.steps[:,None]-ref.selected_steps).float()/ref.hz
        check_due = (self.episodes.steps[:,None] % ref.interval == 0).expand_as(due).clone()
        if self.survivors is not None:
            due &= self.survivors.alive
            action = action.masked_fill(~self.survivors.alive[..., None], 0.)
        ref.accept(action[..., 4:], state, self.episodes.steps, mask=due)
        # Rebase the potential before moving. Changing a self-selected goal is
        # never credited as exploration or a target-arrival reward.
        _, _, self.last_potential, self.last_metrics = self._build(state)
        cell = torch.floor((ref.positions-self.mapper.origin_xyz)/self.mapper.resolution).long()
        z, y, x = self.mapper.shape_zyx
        inside = ((cell >= 0) & (cell < cell.new_tensor([x, y, z]))).all(-1)
        index = cell[..., 0].clamp(0, x-1) + x*(cell[..., 1].clamp(0, y-1)+y*cell[..., 2].clamp(0, z-1))
        map_state = self.mapper.state.flatten(1).gather(1, index)
        invalid = due & (~inside | (map_state != 0))
        generations = ref.generation.clone()
        observation, critic, reward, done, info = super().step(action[..., :4])
        penalty = -float(self.cfg['student_viewpoint']['invalid_goal_penalty'])*invalid.float()
        reward = reward + self.cfg['reward']['total_scale']*penalty
        info['reward_components']['student_invalid_goal'] = penalty
        info.update(student_goal_selected=due.clone(), student_goal_invalid=invalid,
                    student_goal_age_s=age_before, student_goal_check_due=check_due,
                    student_goal_known_free=inside & (map_state == 0),
                    student_goal_generation=generations, reference_switched=due.clone(),
                    reference_source='student_policy',
                    expert_pose_provider_active=self.pose_teacher is not None)
        if self.pose_teacher is not None:
            self.pose_teacher.observe_transition(info, done)
        return observation, critic, reward, done, info
