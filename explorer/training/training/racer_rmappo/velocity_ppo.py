"""Recurrent MAPPO update for velocity_exploration_v1."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from .storage import generalized_advantage_estimate
from .velocity_reference import require_reference_compatibility
from .velocity_imitation import imitation_coefficient, masked_imitation_loss
from .velocity_agent_metrics import PerAgentVelocityMetrics
from .velocity_exploration_contract import require_policy_clock_compatibility
from .velocity_exploration_model import CentralizedTeamTransformerCritic, make_velocity_actor
from .velocity_long_run import long_run_learning_rate


class VelocityRollout:
    def __init__(self):
        self.observations, self.critic = {}, {}
        self.fields = {key: [] for key in (
            "actions", "log_probs", "values", "rewards", "dones", "episode_starts", "hidden"
        )}

    @staticmethod
    def _compact(value):
        value = value.detach()
        return value if value.dtype == torch.bool else value.to(torch.float16)

    def add(self, observation, critic, **fields):
        for key, value in observation.items():
            packed = (value.detach() if key in ('policy_pose', 'student_goal', 'goal_lower', 'goal_upper')
                      else self._compact(value))
            self.observations.setdefault(key, []).append(packed)
        for key, value in critic.items():
            self.critic.setdefault(key, []).append(self._compact(value))
        for key, value in fields.items():
            self.fields.setdefault(key, []).append(value.detach())

    def stack(self):
        result = {key: torch.stack(value) for key, value in self.fields.items()}
        result["observations"] = {key: torch.stack(value) for key, value in self.observations.items()}
        result["critic"] = {key: torch.stack(value) for key, value in self.critic.items()}
        return result


def _float_observation(batch):
    return {key: value if value.dtype == torch.bool else value.float() for key, value in batch.items()}


def parameter_gradient_norm(parameters):
    """Read a network's norm before clipping without changing gradients."""
    gradients=[p.grad.detach().reshape(-1) for p in parameters if p.grad is not None]
    if not gradients:
        return 0.
    return float(torch.linalg.vector_norm(torch.cat(gradients)).detach())


def should_stop_ppo_after_epoch(epoch_kls, target_kl: float) -> bool:
    """Apply the PPO KL guard to a complete epoch, not an individual mini-batch."""
    if not epoch_kls:
        return False
    mean_kl = math.fsum(float(value) for value in epoch_kls) / len(epoch_kls)
    return mean_kl > float(target_kl)


def clip_network_gradients(actor_parameters,critic_parameters,limit,mode='joint'):
    """Keep critic gradient magnitude from setting the actor's clip factor."""
    actor_parameters=list(actor_parameters);critic_parameters=list(critic_parameters)
    actor=parameter_gradient_norm(actor_parameters);critic=parameter_gradient_norm(critic_parameters)
    if mode=='separate_actor_critic':
        torch.nn.utils.clip_grad_norm_(actor_parameters,limit,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(critic_parameters,limit,error_if_nonfinite=True)
        gradient=math.hypot(actor,critic)
        actor_scale=min(1.,limit/(actor+1e-6));critic_scale=min(1.,limit/(critic+1e-6))
        shared=0.
    elif mode=='joint':
        gradient=float(torch.nn.utils.clip_grad_norm_(actor_parameters+critic_parameters,limit,error_if_nonfinite=True))
        actor_scale=critic_scale=min(1.,limit/(gradient+1e-6));shared=float(gradient>limit)
    else:raise ValueError('unknown gradient clip mode')
    return dict(actor=actor,critic=critic,gradient=gradient,actor_scale=actor_scale,
                critic_scale=critic_scale,shared=shared)


def value_fit_statistics(values,returns):
    variance=returns.var(unbiased=False)
    defined=bool(variance>1e-8)
    residual=returns-values
    return {'optimization/explained_variance_before_update':
                float(1.-residual.var(unbiased=False)/variance) if defined else 0.,
            'optimization/explained_variance_defined':float(defined),
            'optimization/value_prediction_mean':float(values.mean()),
            'optimization/value_prediction_std':float(values.std(unbiased=False)),
            'optimization/value_mse_before_update':float(residual.square().mean())}


class VelocityMAPPOTrainer:
    def __init__(self, cfg, backend):
        self.cfg, self.backend = cfg, backend
        self.device = torch.device(cfg["training"]["device"])
        torch.manual_seed(int(cfg["training"]["seed"]))
        network, observation = cfg["network"], cfg["observation"]
        self.actor = make_velocity_actor(cfg).to(self.device)
        self.critic = CentralizedTeamTransformerCritic(
            agent_state_dim=network["critic_agent_state_dim"],
            global_map_channels=network["critic_global_map_channels"],
            width=network["attention_width"], heads=network["attention_heads"],
            layers=network["attention_layers"],
            privileged_agent_dim=network.get('critic_privileged_agent_dim',0),
            policy_memory_dim=network.get('critic_policy_memory_dim',0),
        ).to(self.device)
        self.parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=cfg["ppo"]["learning_rate"], eps=1.0e-5)
        self.update_index, self.agent_transitions = 0, 0
        self.initialized_from = None
        self.teacher_origin_agent_transitions = None
        self.output = Path(cfg["training"]["output_dir"])
        if not self.output.is_absolute():
            self.output = Path(__file__).resolve().parents[3] / self.output
        self.output.mkdir(parents=True, exist_ok=True)

    def _critic(self, critic):
        extras = {key:critic[key].float() for key in ('privileged_agent','policy_memory') if key in critic}
        return self.critic(critic["agent_state"].float(), critic["global_map"].float(), **extras)

    def _with_policy_memory(self, critic, hidden):
        if self.cfg['network'].get('critic_policy_memory_dim',0):
            return dict(critic,policy_memory=hidden.detach().clone())
        return critic

    def collect(self, observation, critic, hidden, episode_start):
        storage, sums = VelocityRollout(), {}
        per_agent = PerAgentVelocityMetrics(self.backend.num_agents, self.device)
        teacher_agent_sums = {}
        pose_teacher = getattr(self.backend,'pose_teacher',None)
        pose_before = pose_teacher.diagnostic_snapshot() if pose_teacher is not None else None
        geofence_blocked_sum = torch.zeros(self.backend.num_agents, device=self.device)
        geofence_observed = False
        episode_count = 0
        maximum_radius = 0.0
        for _ in range(int(self.cfg["ppo"]["num_steps"])):
            teacher = getattr(self.backend, 'training_teacher', None)
            target = None
            pose_auxiliary = {}
            if getattr(self.backend, 'pose_teacher', None) is not None:
                from .learned_viewpoint import pose_supervision_weight
                if pose_supervision_weight(self.cfg['student_viewpoint']['teacher'], self.agent_transitions) > 0:
                    pose_auxiliary = self.backend.pose_supervision(observation)
            if teacher is not None:
                if self.teacher_origin_agent_transitions is None:
                    self.teacher_origin_agent_transitions = self.agent_transitions
                target = teacher.act(self.backend.probe.state(local=True), self.backend.scheduler.active_region,
                                     self.backend.control_steps, depth_history=self.backend.history.depth)
            hidden_before = hidden
            critic = self._with_policy_memory(critic, hidden_before)
            with torch.no_grad():
                action, log_prob, entropy, next_hidden = self.actor.step(observation, hidden)
                value = self._critic(critic)
            next_observation, next_critic, reward, done, info = self.backend.step(action)
            per_agent.observe(info)
            if 'applied_world_velocity_mps' in info and 'horizontal_geofence_margin_m' in info:
                blocked = ((info['horizontal_geofence_margin_m'] < 1.) &
                           (torch.linalg.vector_norm(info['command_body_velocity_mps'][..., :2], dim=-1) > .3) &
                           (torch.linalg.vector_norm(info['applied_world_velocity_mps'][..., :2], dim=-1) < .1))
                geofence_blocked_sum += blocked.float().mean(dim=0)
                geofence_observed = True
            auxiliary = dict(pose_auxiliary)
            if pose_auxiliary:
                name = 'teacher/pose_label_fraction'
                sums[name] = sums.get(name, 0.) + float(pose_auxiliary['teacher_pose_mask'].any(-1).float().mean())
            if 'student_goal_selected' in info:
                for name, value in (('decision_fraction', info['student_goal_selected']),
                                    ('invalid_fraction', info['student_goal_invalid'])):
                    key = 'student_goal/'+name
                    sums[key] = sums.get(key, 0.) + float(value.float().mean())
                for name in ('student_goal_age_s','student_goal_check_due'):
                    if name in info:
                        key='student_goal/'+name.removeprefix('student_goal_')
                        sums[key]=sums.get(key,0.)+float(info[name].float().mean())
            if target is not None:
                teacher_reward, parts = teacher.transition(info)
                auxiliary = dict(teacher_actions=target['actions'], teacher_mask=target['mask'])
                if self.cfg['training_teacher'].get('reward_enabled', True):
                    reward = reward + teacher_reward
                    ratio = teacher.cfg['reward_scale']/float(self.cfg['reward'].get('total_scale', 1.))
                    for key in ('teacher_potential', 'teacher_arrival'):
                        info['reward_components'][key] = parts[key]*ratio
                for key, statistic in dict(translation_label_fraction=target['mask'][...,0].float().mean(),
                                       selected_goal_fraction=target['selected_goals']/(self.backend.num_worlds*self.backend.num_agents),
                                       arrival_rate=float(parts['arrivals'].mean())).items():
                    name = 'teacher/'+key
                    sums[name] = sums.get(name, 0.)+float(statistic)
                valid_translation = target['mask'][..., 0].float()
                label_statistics = {
                    'translation_label_fraction': valid_translation,
                    'forward_label_fraction': valid_translation * (target['actions'][..., 0] > .05),
                    'translation_label_off_height_fraction': valid_translation * (
                        (info['position_local'][..., 2] - teacher.cfg.get('height_m', 1.5)).abs() > .25),
                    'opposed_yaw_action_fraction': target['mask'][..., 3].float() * (
                        (action[..., 3] * target['actions'][..., 3] < 0.) &
                        (target['actions'][..., 3].abs() > .1)),
                    'potential_raw': parts['teacher_potential'],
                    'arrival_raw': parts['teacher_arrival'],
                }
                for key, statistic in label_statistics.items():
                    averaged = statistic.detach().float().mean(dim=0)
                    teacher_agent_sums[key] = teacher_agent_sums.get(key, 0.) + averaged
            done_agents = done[:, None].expand(-1, self.backend.num_agents)
            storage.add(
                observation, critic, actions=action, log_probs=log_prob, values=value,
                rewards=reward, dones=done_agents, episode_starts=episode_start, hidden=hidden_before, **auxiliary,
            )
            for key, component in info["reward_components"].items():
                sums[f"reward/{key}"] = sums.get(f"reward/{key}", 0.0) + float(component.mean())
            if 'information_gain_multiplier' in info:
                sums['env/information_gain_multiplier'] = sums.get('env/information_gain_multiplier', 0.) + float(
                    info['information_gain_multiplier'].mean())
                sums['env/late_coverage_world_fraction'] = sums.get('env/late_coverage_world_fraction', 0.) + float(
                    (info['information_gain_multiplier'] > 1.).float().mean())
            for name in ('lidar_frame_fresh', 'lidar_frame_age_s', 'lidar_valid_bin_fraction', 'lidar_has_valid_return', 'lidar_visibility_score',
                         'dynamic_detection_count', 'dynamic_track_count', 'static_endpoint_withheld_fraction',
                         'dynamic_surface_gap_m', 'dynamic_collision'):
                if name in info:
                    key = 'env/'+name
                    sums[key] = sums.get(key, 0.)+float(info[name].float().mean())
            if 'reference_is_viewpoint' in info:
                for name,value in (('valid_viewpoint_reference_fraction',info['reference_is_viewpoint'].float()),
                                   ('reference_expected_gain_voxels',info['reference_expected_gain']),
                                   ('reference_switch_fraction',info['reference_switched'].float())):
                    key='env/'+name
                    sums[key]=sums.get(key,0.)+float(value.mean())
            if 'reference_kind' in info:
                for name,value in (('reference_scan_fraction',(info['reference_kind']==0).float()),
                    ('reference_transfer_fraction',(info['reference_kind']==2).float()),
                    ('reference_recovery_fraction',(info['reference_kind']==3).float()),
                    ('reference_realized_gain_voxels',info['reference_realized_gain'])):
                    key='env/'+name
                    sums[key]=sums.get(key,0.)+float(value.mean())
            for name in ('reference_destination_age_s','reference_destination_stagnation_s','reference_destination_route_m'):
                if name in info:
                    key='env/'+name
                    sums[key]=sums.get(key,0.)+float(info[name].mean())
            for name in ('cleanup_task_active','cleanup_task_age_s','cleanup_task_stagnation_s',
                         'cleanup_task_remaining_route_m','cleanup_patch_count'):
                if name in info:
                    key='env/'+name
                    sums[key]=sums.get(key,0.)+float(info[name].float().mean())
            sums["env/collision_rate"] = sums.get("env/collision_rate", 0.0) + float(info["collision"].any(-1).float().mean())
            sums["env/home_coverage"] = sums.get("env/home_coverage", 0.0) + float(info["home_coverage"].mean())
            sums["env/home_coverage_min"] = sums.get("env/home_coverage_min", 0.0) + float(
                info["home_coverage"].amin(dim=-1).mean()
            )
            sums["env/home_coverage_range"] = sums.get("env/home_coverage_range", 0.0) + float(
                (info["home_coverage"].amax(dim=-1) - info["home_coverage"].amin(dim=-1)).mean()
            )
            sums["env/new_voxels"] = sums.get("env/new_voxels", 0.0) + float(info["team_unique_new_voxels"].mean())
            if 'team_unique_new_columns' in info:
                sums['env/new_area_m2'] = sums.get('env/new_area_m2', 0.) + float(
                    info['team_unique_new_columns'].mean()) * self.cfg['mapping']['resolution_m'] ** 2
            if 'team_unique_new_free_voxels' in info:
                sums['env/new_free_volume_m3'] = sums.get('env/new_free_volume_m3', 0.) + float(
                    info['team_unique_new_free_voxels'].mean()) * self.cfg['mapping']['resolution_m'] ** 3
            if 'online_home_coverage' in info:
                sums['env/online_home_coverage'] = sums.get('env/online_home_coverage', 0.) + float(info['online_home_coverage'].mean())
            sums["env/assigned_new_voxels"] = sums.get("env/assigned_new_voxels", 0.0) + float(info["assigned_new_voxels"].mean())
            assigned_total = info["assigned_new_voxels"].sum()
            team_total = info["team_unique_new_voxels"].sum().clamp_min(1.0)
            sums["env/assigned_information_fraction"] = sums.get("env/assigned_information_fraction", 0.0) + float(assigned_total / team_total)
            radius = torch.linalg.vector_norm(info["position_local"][..., :2], dim=-1)
            sums["env/mean_radius_m"] = sums.get("env/mean_radius_m", 0.0) + float(radius.mean())
            maximum_radius = max(maximum_radius, float(radius.max()))
            for quantile in (0.10, 0.25, 0.50, 0.75, 0.90):
                name = f"env/radius_q{int(quantile * 100):02d}_m"
                sums[name] = sums.get(name, 0.0) + float(torch.quantile(radius, quantile))
            sums["env/support_fraction"] = sums.get("env/support_fraction", 0.0) + float(info["supporting"].float().mean())
            sums["env/min_peer_center_distance_m"] = sums.get(
                "env/min_peer_center_distance_m", 0.0
            ) + float(info["nearest_peer_center_distance_m"].amin(dim=-1).mean())
            sums["env/team_complete_fraction"] = sums.get(
                "env/team_complete_fraction", 0.0
            ) + float(info["team_completed"].float().mean())
            sums["policy/rollout_entropy"] = sums.get("policy/rollout_entropy", 0.0) + float(entropy.mean())
            sums["policy/mean_body_vx_action"] = sums.get("policy/mean_body_vx_action", 0.0) + float(action[..., 0].mean())
            sums["policy/reverse_action_fraction"] = sums.get("policy/reverse_action_fraction", 0.0) + float((action[..., 0] < 0.0).float().mean())
            measured_forward = info["body_velocity_local_mps"][..., 0]
            sums["policy/mean_body_vx_mps"] = sums.get("policy/mean_body_vx_mps", 0.0) + float(measured_forward.mean())
            sums["policy/measured_reverse_fraction"] = sums.get("policy/measured_reverse_fraction", 0.0) + float((measured_forward < -0.05).float().mean())
            sums["policy/mean_forward_command_mps"] = sums.get("policy/mean_forward_command_mps", 0.0) + float(info["command_body_velocity_mps"][..., 0].mean())
            sums["policy/mean_abs_yaw_command_rps"] = sums.get("policy/mean_abs_yaw_command_rps", 0.0) + float(info["command_yaw_rate_rps"].abs().mean())
            sums["policy/mean_abs_yaw_rate_rps"] = sums.get("policy/mean_abs_yaw_rate_rps", 0.0) + float(info["measured_yaw_rate_rps"].abs().mean())
            sums["policy/abs_lateral_action"] = sums.get("policy/abs_lateral_action", 0.0) + float(action[..., 1].abs().mean())
            sums["policy/abs_vertical_action"] = sums.get("policy/abs_vertical_action", 0.0) + float(action[..., 2].abs().mean())
            sums["policy/abs_yaw_action"] = sums.get("policy/abs_yaw_action", 0.0) + float(action[..., 3].abs().mean())
            episode_count += int(done.sum())
            hidden = next_hidden * (~done_agents).unsqueeze(-1)
            episode_start = done_agents
            observation, critic = next_observation, next_critic
        with torch.no_grad():
            bootstrap = self._critic(self._with_policy_memory(critic, hidden))
        batch = storage.stack()
        advantage, returns = generalized_advantage_estimate(
            batch["rewards"].float(), batch["values"].float(), batch["dones"], bootstrap,
            self.cfg["ppo"]["gamma_per_step"], self.cfg["ppo"]["gae_lambda_per_step"],
        )
        batch["advantages"], batch["returns"] = advantage, returns
        steps = int(self.cfg["ppo"]["num_steps"])
        metrics = {key: value / steps for key, value in sums.items()}
        if 'student_goal/decision_fraction' in metrics:
            metrics['student_goal/selections_per_second'] = metrics['student_goal/decision_fraction']*self.cfg['timing']['policy_hz']
        if pose_teacher is not None:
            metrics.update(pose_teacher.diagnostics_since(pose_before))
        for agent in per_agent.report()['agents']:
            index = agent.pop('agent')
            metrics.update({f'agent/{index}/{key}': value for key, value in agent.items()})
        for key, values in teacher_agent_sums.items():
            for index, value in enumerate((values / steps).cpu().tolist()):
                metrics[f'teacher/agent_{index}/{key}'] = value
        if geofence_observed:
            values = (geofence_blocked_sum / steps).cpu().tolist()
            metrics['env/geofence_blocked_fraction'] = sum(values) / len(values)
            metrics.update({f'agent/{index}/geofence_blocked_fraction': value
                            for index, value in enumerate(values)})
        metrics.update({
            "rollout/reward_mean": float(batch["rewards"].float().mean()),
            "rollout/reward_std": float(batch["rewards"].float().std(unbiased=False)),
            "episode/count": episode_count,
            "env/max_radius_m": maximum_radius,
        })
        return batch, observation, critic, hidden, episode_start, metrics

    def update(self, batch):
        ppo = self.cfg["ppo"]
        advantages = batch["advantages"]
        diagnostics = {
            'optimization/return_mean':float(batch['returns'].mean()),
            'optimization/return_std':float(batch['returns'].std(unbiased=False)),
            'optimization/raw_advantage_mean':float(advantages.mean()),
            'optimization/raw_advantage_std':float(advantages.std(unbiased=False)),
        }
        diagnostics.update(value_fit_statistics(batch['values'].float(),batch['returns'].float()))
        value_clip_range=float(ppo.get('value_clip_range', ppo['clip_ratio']))
        if not math.isfinite(value_clip_range) or value_clip_range<=0:
            raise ValueError('value_clip_range must be finite and positive')
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1.0e-6)
        total_steps, worlds = batch["log_probs"].shape[:2]
        length = int(ppo["recurrent_sequence_length"])
        sequences = [(start, world) for start in range(0, total_steps, length) for world in range(worlds)]
        totals, updates, stopped = {}, 0, False
        teacher_settings = self.cfg.get('training_teacher', {})
        imitation_weight = imitation_coefficient(teacher_settings, self.agent_transitions,
            self.teacher_origin_agent_transitions if self.teacher_origin_agent_transitions is not None else self.agent_transitions)
        if imitation_weight and 'teacher_actions' not in batch:
            raise ValueError('imitation enabled without observed-map teacher labels')
        from .learned_viewpoint import is_student_policy, pose_supervision_weight, pose_supervision_loss
        student = is_student_policy(self.cfg)
        pose_weight = (pose_supervision_weight(self.cfg['student_viewpoint']['teacher'], self.agent_transitions)
                       if student else 0.)
        if pose_weight and 'teacher_poses' not in batch:
            raise ValueError('pose supervision enabled without training-only pose labels')
        for _ in range(int(ppo["update_epochs"])):
            if stopped:
                break
            order = torch.randperm(len(sequences), device=self.device)
            epoch_kls = []
            for chunk in torch.tensor_split(order, min(int(ppo["num_minibatches"]), len(sequences))):
                selected = [sequences[int(index)] for index in chunk]
                def seq(value):
                    return torch.stack([value[start:start + length, world] for start, world in selected], dim=1)
                observation = _float_observation({key: seq(value) for key, value in batch["observations"].items()})
                actions, starts = seq(batch["actions"]), seq(batch["episode_starts"])
                initial_hidden = torch.stack([batch["hidden"][start, world] for start, world in selected])
                pose_imitation = actions.new_zeros(())
                if pose_weight:
                    new_log, entropy, goal_means = self.actor.evaluate_sequence(
                        observation, initial_hidden, actions, starts, return_goal_means=True)
                    pose_imitation = pose_supervision_loss(goal_means, seq(batch['teacher_poses']),
                                                           seq(batch['teacher_pose_mask']))
                    imitation = new_log.new_zeros(())
                elif imitation_weight:
                    new_log, entropy, means = self.actor.evaluate_sequence(
                        observation, initial_hidden, actions, starts, return_means=True)
                    imitation = masked_imitation_loss(means, seq(batch['teacher_actions']), seq(batch['teacher_mask']))
                else:
                    new_log, entropy = self.actor.evaluate_sequence(observation, initial_hidden, actions, starts)
                    imitation = new_log.new_zeros(())
                critic_agent = seq(batch["critic"]["agent_state"]).float()
                critic_map = seq(batch["critic"]["global_map"]).float()
                sequence_steps, minibatch_worlds = critic_agent.shape[:2]
                extras = {key:seq(batch['critic'][key]).float().flatten(0,1)
                          for key in ('privileged_agent','policy_memory') if key in batch['critic']}
                values = self.critic(
                    critic_agent.reshape(sequence_steps * minibatch_worlds, self.backend.num_agents, -1),
                    critic_map.reshape(sequence_steps * minibatch_worlds, *critic_map.shape[2:]),
                    **extras,
                ).reshape(sequence_steps, minibatch_worlds, self.backend.num_agents)
                old_log, advantage = seq(batch["log_probs"]), seq(advantages)
                log_ratio = new_log - old_log
                ratio = log_ratio.exp()
                policy_loss = -torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1.0 - ppo["clip_ratio"], 1.0 + ppo["clip_ratio"]) * advantage,
                ).mean()
                old_value, returns = seq(batch["values"]).float(), seq(batch["returns"])
                clipped_value = old_value + (values - old_value).clamp(-value_clip_range, value_clip_range)
                value_loss = 0.5 * torch.maximum(
                    (values - returns).square(), (clipped_value - returns).square()
                ).mean()
                entropy_mean = entropy.mean()
                loss = (policy_loss + ppo["value_coefficient"] * value_loss
                        - ppo["entropy_coefficient"] * entropy_mean
                        + imitation_weight*imitation + pose_weight*pose_imitation)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite velocity MAPPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients=clip_network_gradients(self.actor.parameters(),self.critic.parameters(),
                    ppo['max_grad_norm'],ppo.get('gradient_clip_mode','joint'))
                actor_gradient,critic_gradient,gradient=gradients['actor'],gradients['critic'],gradients['gradient']
                self.optimizer.step()
                approximate_kl = float(((ratio - 1.0) - log_ratio).mean().detach())
                row = {
                    "loss/total": float(loss.detach()), "loss/policy": float(policy_loss.detach()),
                    "loss/value": float(value_loss.detach()), "policy/entropy": float(entropy_mean.detach()),
                    "policy/approx_kl": approximate_kl, "policy/clip_fraction": float(((ratio - 1.0).abs() > ppo["clip_ratio"]).float().mean()),
                    "policy/gradient_norm": float(gradient),
                    'optimization/actor_gradient_norm':actor_gradient,
                    'optimization/critic_gradient_norm':critic_gradient,
                    'optimization/global_gradient_clip_fraction':gradients['shared'],
                    'optimization/actor_gradient_clip_fraction':float(gradients['actor_scale']<1.),
                    'optimization/critic_gradient_clip_fraction':float(gradients['critic_scale']<1.),
                    'optimization/actor_gradient_clip_scale':gradients['actor_scale'],
                    'optimization/critic_gradient_clip_scale':gradients['critic_scale'],
                    'optimization/value_unclipped_mse':float((values-returns).square().mean().detach()),
                    'optimization/value_clip_fraction':float(((values-old_value).abs()>value_clip_range).float().mean()),
                }
                if 'teacher_actions' in batch:
                    row.update({'loss/imitation': float(imitation.detach()), 'imitation/weight': imitation_weight,
                                'imitation/valid_dimension_fraction': float(seq(batch['teacher_mask']).float().mean())})
                if student:
                    row.update({'loss/pose_imitation': float(pose_imitation.detach()),
                        'teacher/pose_weight': pose_weight,
                        'optimization/goal_head_gradient_norm': parameter_gradient_norm(self.actor.goal_mean.parameters()),
                        'teacher/pose_valid_dimension_fraction': (float(seq(batch['teacher_pose_mask']).float().mean())
                            if 'teacher_pose_mask' in batch else 0.)})
                for key, value in row.items(): totals[key] = totals.get(key, 0.0) + value
                updates += 1
                epoch_kls.append(approximate_kl)
            if should_stop_ppo_after_epoch(epoch_kls, ppo["target_kl"]):
                stopped = True
        result = {key: value / max(updates, 1) for key, value in totals.items()}
        result.update(diagnostics)
        result["policy/early_stop_kl"] = float(stopped)
        result["optimization/minibatch_updates"] = updates
        return result

    def save(self, name):
        path = self.output / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save({
            "schema": "velocity_exploration_v1", "actor": self.actor.state_dict(),
            "actor_architecture": self.cfg['policy'].get('architecture', 'velocity_exploration_v1'),
            "critic": self.critic.state_dict(), "optimizer": self.optimizer.state_dict(),
            "config": self.cfg, "update_index": self.update_index,
            "flight_model_contract": getattr(self.backend, "flight_model_contract", None),
            "agent_transitions": self.agent_transitions,
            "initialized_from": self.initialized_from,
            "teacher_origin_agent_transitions": self.teacher_origin_agent_transitions,
        }, temporary)
        temporary.replace(path)
        return path

    def load(self, path, *, allow_reference_transfer=False, allow_volume_transfer=False):
        checkpoint = torch.load(Path(path).expanduser(), map_location=self.device, weights_only=True)
        if checkpoint.get("schema") != "velocity_exploration_v1":
            raise ValueError("checkpoint is not velocity_exploration_v1")
        saved = checkpoint.get("config", {})
        from .explorable_volume import volume_feature_transfer
        volume_transfer = volume_feature_transfer(saved, self.cfg, allow_transfer=allow_volume_transfer)
        # 2026-10-16: old Hummingbird runs cannot silently resume as SU17.
        # Explicit weights-only initialization remains available for transfer.
        if checkpoint.get("flight_model_contract") != getattr(self.backend, "flight_model_contract", None):
            raise ValueError("checkpoint/runtime flight model differs; use explicit weights-only initialization for transfer")
        require_reference_compatibility(saved, self.cfg, allow_transfer=allow_reference_transfer or volume_transfer)
        require_policy_clock_compatibility(saved, self.cfg)
        for section in ("policy", "observation", "network"):
            if section == 'observation' and volume_transfer:
                continue
            if saved.get(section) != self.cfg.get(section):
                raise ValueError(f"checkpoint/runtime {section} contract differs")
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        self.critic.load_state_dict(checkpoint["critic"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update_index = int(checkpoint.get("update_index", 0))
        self.agent_transitions = int(checkpoint.get("agent_transitions", 0))
        self.teacher_origin_agent_transitions = checkpoint.get('teacher_origin_agent_transitions')
        if getattr(self.backend, 'training_teacher', None) is not None and self.teacher_origin_agent_transitions is None:
            self.teacher_origin_agent_transitions = self.agent_transitions
        self.initialized_from = checkpoint.get("initialized_from")
        # A resumed run may deliberately lower its learning rate after a
        # KL-triggered early-stop streak.  Apply the active config before the
        # next optimizer step, rather than waiting for the end of that update.
        if self.cfg["ppo"].get("learning_rate_schedule") == "linear":
            remaining = max(
                0.0,
                1.0 - self.agent_transitions / float(self.cfg["training"]["total_agent_transitions"]),
            )
            resumed_lr = float(self.cfg["ppo"]["learning_rate"]) * remaining
            for group in self.optimizer.param_groups:
                group["lr"] = resumed_lr
        elif self.cfg['ppo'].get('learning_rate_schedule') == 'long_run_warmup_cosine':
            for group in self.optimizer.param_groups:
                group['lr'] = long_run_learning_rate(self.cfg['ppo'], self.update_index)

    def initialize_weights(self, path):
        """Transfer learned features across team sizes with fresh PPO state.

        The shared actor and both Transformer encoders are independent of the
        number of teammate tokens.  Team-size transfer therefore loads network
        weights but deliberately starts a new optimizer, update counter and
        transition counter.
        """
        source = Path(path).expanduser().resolve()
        checkpoint = torch.load(source, map_location=self.device, weights_only=True)
        if checkpoint.get("schema") != "velocity_exploration_v1":
            raise ValueError("checkpoint is not velocity_exploration_v1")
        saved = checkpoint.get("config", {})
        from .mid360_contract import require_sensor_compatibility
        require_sensor_compatibility(saved, self.cfg)
        if saved.get("policy") != self.cfg.get("policy") or saved.get("network") != self.cfg.get("network"):
            raise ValueError("checkpoint/runtime policy or network contract differs")
        ignored_observation_fields = {"max_neighbors"}
        saved_observation = {
            key: value for key, value in saved.get("observation", {}).items()
            if key not in ignored_observation_fields
        }
        runtime_observation = {
            key: value for key, value in self.cfg.get("observation", {}).items()
            if key not in ignored_observation_fields
        }
        if saved_observation != runtime_observation:
            raise ValueError("checkpoint/runtime observation feature contract differs")
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        self.critic.load_state_dict(checkpoint["critic"], strict=True)
        self.update_index, self.agent_transitions = 0, 0
        self.initialized_from = str(source)

    def train(self, *, max_updates: int | None = None, on_checkpoint=None):
        observation, critic = self.backend.reset()
        hidden = self.actor.initial_hidden(self.backend.num_worlds, self.backend.num_agents, self.device)
        episode_start = torch.ones(
            self.backend.num_worlds, self.backend.num_agents, dtype=torch.bool, device=self.device
        )
        transitions_per_update = int(self.cfg["ppo"]["num_steps"]) * self.backend.num_worlds * self.backend.num_agents
        remaining = max(0, int(self.cfg["training"]["total_agent_transitions"]) - self.agent_transitions)
        target_updates = math.ceil(remaining / transitions_per_update)
        if max_updates is not None:
            target_updates = min(target_updates, int(max_updates))
        if target_updates < 1:
            return self.save("checkpoint_final.pt")
        started = time.monotonic()
        metric_path = self.output / "metrics.jsonl"
        for _ in range(target_updates):
            used_lr = self.optimizer.param_groups[0]['lr']
            batch, observation, critic, hidden, episode_start, metrics = self.collect(
                observation, critic, hidden, episode_start
            )
            metrics.update(self.update(batch))
            # Rollout tensors are large. Release them before a resident evaluation
            # child uses the GPU; keep the current sampler/GRU/world state alive.
            del batch
            self.optimizer.zero_grad(set_to_none=True)
            self.update_index += 1
            self.agent_transitions += transitions_per_update
            if self.cfg["ppo"]["learning_rate_schedule"] == "linear":
                fraction = max(0.0, 1.0 - self.agent_transitions / self.cfg["training"]["total_agent_transitions"])
                for group in self.optimizer.param_groups:
                    group["lr"] = self.cfg["ppo"]["learning_rate"] * fraction
            elif self.cfg['ppo'].get('learning_rate_schedule') == 'long_run_warmup_cosine':
                for group in self.optimizer.param_groups:
                    group['lr'] = long_run_learning_rate(self.cfg['ppo'], self.update_index)
            metrics.update({
                "update": self.update_index, "agent_transitions": self.agent_transitions,
                "wall_seconds": time.monotonic() - started, "learning_rate": self.optimizer.param_groups[0]["lr"],
                "learning_rate_used": used_lr,
            })
            if any(not math.isfinite(float(value)) for value in metrics.values() if isinstance(value, (int, float))):
                raise FloatingPointError('nonfinite training metric; refusing to continue long training')
            with metric_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics, sort_keys=True) + "\n")
            print(json.dumps(metrics, sort_keys=True), flush=True)
            if self.update_index % int(self.cfg["training"]["checkpoint_interval_updates"]) == 0:
                checkpoint = self.save(f"checkpoint_{self.update_index:06d}.pt")
                if on_checkpoint is not None and not on_checkpoint(
                        checkpoint, self.update_index, (observation, critic, hidden, episode_start)):
                    break
        return self.save("checkpoint_final.pt")

