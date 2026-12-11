"""One recurrent policy with learned low-rate poses and 10 Hz motion actions.

The motion distribution is explicitly conditioned on the STUDENT'S sampled
pose. PPO scores both distributions on pose-decision steps, and only motion
between decisions. An auxiliary pose label is never an actor input.
"""
import torch
from torch import nn
from torch.distributions import Normal

from .model import _orthogonal_init
from .velocity_exploration_model import VelocityExplorationActor, LocalVoxelEncoder
from .learned_viewpoint import decode_pose, goal_features


class StudentViewpointVelocityActor(VelocityExplorationActor):
    def __init__(self, *, student_settings, **kwargs):
        super().__init__(**kwargs)
        self.settings = student_settings
        self.action_dim = 8
        self.global_encoder = LocalVoxelEncoder(7, 128)
        self.ego_task_encoder = nn.Sequential(
            nn.Linear(int(kwargs.get('ego_dim', 15))+int(kwargs.get('task_dim', 12))+2, 128),
            nn.LayerNorm(128), nn.ELU())
        width = int(kwargs.get('attention_width', 128))
        self.fusion = nn.Sequential(nn.Linear(128*4+width, self.hidden_size),
                                    nn.LayerNorm(self.hidden_size), nn.ELU())
        self.goal_mean = nn.Linear(self.hidden_size, 4)
        self.goal_log_std = nn.Parameter(torch.full((4,), float(student_settings['initial_goal_log_std'])))
        self.motion_context = nn.Sequential(nn.Linear(self.hidden_size+5, self.hidden_size), nn.ELU())
        self.action_mean = nn.Linear(self.hidden_size, 4)
        # The parent created four action log std entries before action_dim=8.
        for module in (self.ego_task_encoder, self.fusion, self.goal_mean, self.motion_context, self.action_mean):
            module.apply(_orthogonal_init)
        nn.init.orthogonal_(self.goal_mean.weight, .01)
        nn.init.zeros_(self.goal_mean.bias)
        nn.init.orthogonal_(self.action_mean.weight, .01)
        nn.init.zeros_(self.action_mean.bias)

    def _next_hidden(self, observation, hidden):
        depth, local, global_map = (observation[k] for k in ('depth', 'local_map', 'observed_global'))
        leading = depth.shape[:-3]
        visual = self.depth_encoder(depth.reshape(-1, *depth.shape[-3:])).reshape(*leading, -1)
        mapping = self.map_encoder(local.reshape(-1, *local.shape[-4:])).reshape(*leading, -1)
        overview = self.global_encoder(global_map.reshape(-1, *global_map.shape[-4:])).reshape(*leading, -1)
        lower, upper = observation['goal_lower'], observation['goal_upper']
        position_xy = 2*(observation['policy_pose'][..., :2]-lower[..., :2])/(upper[..., :2]-lower[..., :2])-1
        ego_task = self.ego_task_encoder(torch.cat((observation['ego'], observation['task'], position_xy), -1))
        neighbors = self.neighbor_encoder(observation['neighbors'], observation['neighbor_valid'])
        fused = self.fusion(torch.cat((visual, mapping, overview, ego_task, neighbors), -1))
        return self.gru(fused.reshape(-1, self.hidden_size), hidden.reshape(-1, self.hidden_size)).reshape(*leading, -1)

    def _goal_distribution(self, hidden):
        return Normal(self.goal_mean(hidden), self.goal_log_std.clamp(-5., 0.).exp())

    def _motion_distribution(self, hidden, observation, goal_action):
        pose = observation['policy_pose']
        lower, upper = observation['goal_lower'][0, 0], observation['goal_upper'][0, 0]
        position, yaw = decode_pose(goal_action, pose, lower, upper, self.settings['horizontal_range_m'])
        fresh = goal_features(position, yaw, pose, self.settings['horizontal_range_m'])
        cue = torch.where(observation['goal_due'][..., None], fresh, observation['student_goal'])
        context = self.motion_context(torch.cat((hidden, cue), -1))
        return Normal(self.action_mean(context), self.log_std.clamp(-5., 1.).exp())

    def step(self, observation, hidden, deterministic=False):
        hidden = self._next_hidden(observation, hidden)
        goal_dist = self._goal_distribution(hidden)
        goal_raw = goal_dist.mean if deterministic else goal_dist.rsample()
        goal_action = torch.tanh(goal_raw)
        # Conditional policy gradients use the sampled goal as an ACTION, not
        # as a reparameterized hidden route from the motor likelihood.
        motion_dist = self._motion_distribution(hidden, observation, goal_action.detach())
        motion_raw = motion_dist.mean if deterministic else motion_dist.rsample()
        motion = torch.tanh(motion_raw)
        due = observation['goal_due'].to(motion.dtype)
        log_prob = self._log_prob(motion_dist, motion_raw, motion) + due*self._log_prob(goal_dist, goal_raw, goal_action)
        entropy = motion_dist.entropy().sum(-1) + due*goal_dist.entropy().sum(-1)
        return torch.cat((motion, goal_action), -1), log_prob, entropy, hidden

    def evaluate_actions(self, observation, hidden, actions, *, return_means=False, return_goal_means=False):
        if actions.shape[-1] != 8:
            raise ValueError('student policy requires eight joint action coordinates')
        if return_means and return_goal_means:
            raise ValueError('choose motion means or pose means explicitly')
        hidden = self._next_hidden(observation, hidden)
        goal_dist = self._goal_distribution(hidden)
        motion_dist = self._motion_distribution(hidden, observation, actions[..., 4:].detach())
        bounded = actions.clamp(-1+1.e-6, 1-1.e-6)
        raw = torch.atanh(bounded)
        due = observation['goal_due'].to(actions.dtype)
        log_prob = self._log_prob(motion_dist, raw[..., :4], bounded[..., :4])
        log_prob = log_prob + due*self._log_prob(goal_dist, raw[..., 4:], bounded[..., 4:])
        entropy = motion_dist.entropy().sum(-1) + due*goal_dist.entropy().sum(-1)
        result = (log_prob, entropy, hidden)
        if return_means:
            return (*result, torch.tanh(motion_dist.mean))
        if return_goal_means:
            return (*result, torch.tanh(goal_dist.mean))
        return result

    def evaluate_sequence(self, observations, initial_hidden, actions, episode_start, *,
                          return_means=False, return_goal_means=False):
        hidden, logs, entropies, means = initial_hidden, [], [], []
        for step in range(actions.shape[0]):
            hidden = hidden*(~episode_start[step]).unsqueeze(-1)
            obs = {key: value[step] for key, value in observations.items()}
            result = self.evaluate_actions(obs, hidden, actions[step], return_means=return_means,
                                           return_goal_means=return_goal_means)
            log, entropy, hidden = result[:3]
            logs.append(log); entropies.append(entropy)
            if return_means or return_goal_means:
                means.append(result[3])
        result = (torch.stack(logs), torch.stack(entropies))
        return (*result, torch.stack(means)) if return_means or return_goal_means else result
