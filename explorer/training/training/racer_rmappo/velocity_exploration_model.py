"""Actor/critic for decentralized velocity exploration with centralized training."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from .model import DepthEncoder, _orthogonal_init


class LocalVoxelEncoder(nn.Module):
    """Encode a small observed 3-D map; scene truth is never an input."""

    def __init__(self, channels: int, output_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv3d(channels, 16, 3, stride=(1, 2, 2), padding=1),
            nn.ELU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv3d(32, 32, 3, stride=1, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool3d((2, 4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 2 * 4 * 4, output_dim),
            nn.LayerNorm(output_dim),
            nn.ELU(),
        )
        self.apply(_orthogonal_init)

    def forward(self, local_map: Tensor) -> Tensor:
        return self.network(local_map)


class MaskedNeighborTransformer(nn.Module):
    """Attention over unordered teammate messages with an explicit valid mask."""

    def __init__(
        self,
        input_dim: int,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.ELU())
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.ELU())
        self.apply(_orthogonal_init)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        if tokens.shape[:-1] != valid.shape:
            raise ValueError("neighbor tokens and valid mask have incompatible shapes")
        leading = tokens.shape[:-2]
        count = tokens.shape[-2]
        flat_tokens = tokens.reshape(-1, count, tokens.shape[-1])
        flat_valid = valid.reshape(-1, count).to(torch.bool)
        # PyTorch attention produces NaNs if an entire row is padding.  A zero
        # dummy token makes that row numerically defined; it is removed again
        # from the pooled result.
        any_valid = flat_valid.any(dim=1)
        safe_valid = flat_valid.clone()
        safe_valid[~any_valid, 0] = True
        encoded = self.encoder(self.input(flat_tokens), src_key_padding_mask=~safe_valid)
        weights = flat_valid.to(encoded.dtype).unsqueeze(-1)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = torch.where(any_valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return self.output(pooled).reshape(*leading, -1)


class VelocityExplorationActor(nn.Module):
    """Shared decentralized actor producing body velocity and yaw-rate commands."""

    def __init__(
        self,
        *,
        depth_frame_stack: int = 4,
        map_channels: int = 5,
        ego_dim: int = 15,
        task_dim: int = 12,
        neighbor_dim: int = 11,
        attention_width: int = 128,
        attention_heads: int = 4,
        attention_layers: int = 2,
        hidden_size: int = 256,
        initial_log_std: float = -0.7,
        range_validity_and_age: bool = False,
        circular_azimuth: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.action_dim = 4
        self.range_validity_and_age = range_validity_and_age
        self.depth_encoder = DepthEncoder(2*depth_frame_stack+1 if range_validity_and_age else depth_frame_stack,
                                          128, circular_azimuth=circular_azimuth)
        self.map_encoder = LocalVoxelEncoder(map_channels, 128)
        self.ego_task_encoder = nn.Sequential(
            nn.Linear(ego_dim + task_dim, 128), nn.LayerNorm(128), nn.ELU()
        )
        self.neighbor_encoder = MaskedNeighborTransformer(
            neighbor_dim, attention_width, attention_heads, attention_layers
        )
        self.fusion = nn.Sequential(
            nn.Linear(128 + 128 + 128 + attention_width, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.action_mean = nn.Linear(hidden_size, self.action_dim)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), float(initial_log_std)))
        self.apply(_orthogonal_init)
        nn.init.orthogonal_(self.action_mean.weight, 0.01)
        nn.init.zeros_(self.action_mean.bias)

    def initial_hidden(self, worlds: int, agents: int, device: torch.device | str) -> Tensor:
        return torch.zeros(worlds, agents, self.hidden_size, device=device)

    def _sensor_input(self, observation):
        depth = observation['depth']
        if not self.range_validity_and_age:
            return depth
        valid = observation['range_validity']
        age = observation['sensor_age'][..., None, None].expand(*depth.shape[:-3], 1, *depth.shape[-2:])
        return torch.cat((depth, valid, age), -3)

    def _next_hidden(self, observation: Dict[str, Tensor], hidden: Tensor) -> Tensor:
        depth = self._sensor_input(observation)
        local_map = observation["local_map"]
        leading = depth.shape[:-3]
        if tuple(local_map.shape[:-4]) != tuple(leading):
            raise ValueError("depth and local-map leading dimensions differ")
        visual = self.depth_encoder(depth.reshape(-1, *depth.shape[-3:])).reshape(*leading, -1)
        mapping = self.map_encoder(local_map.reshape(-1, *local_map.shape[-4:])).reshape(*leading, -1)
        ego_task = self.ego_task_encoder(torch.cat((observation["ego"], observation["task"]), -1))
        neighbors = self.neighbor_encoder(observation["neighbors"], observation["neighbor_valid"])
        fused = self.fusion(torch.cat((visual, mapping, ego_task, neighbors), dim=-1))
        return self.gru(
            fused.reshape(-1, fused.shape[-1]), hidden.reshape(-1, self.hidden_size)
        ).reshape(*leading, self.hidden_size)

    def _distribution(self, hidden: Tensor) -> Normal:
        mean = self.action_mean(hidden)
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(mean)
        return Normal(mean, std)

    @staticmethod
    def _log_prob(distribution: Normal, raw: Tensor, bounded: Tensor) -> Tensor:
        correction = torch.log(1.0 - bounded.square() + 1.0e-6)
        return (distribution.log_prob(raw) - correction).sum(dim=-1)

    def step(
        self, observation: Dict[str, Tensor], hidden: Tensor, deterministic: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        next_hidden = self._next_hidden(observation, hidden)
        distribution = self._distribution(next_hidden)
        raw = distribution.mean if deterministic else distribution.rsample()
        action = torch.tanh(raw)
        return (
            action,
            self._log_prob(distribution, raw, action),
            distribution.entropy().sum(dim=-1),
            next_hidden,
        )

    def evaluate_actions(
        self, observation: Dict[str, Tensor], hidden: Tensor, actions: Tensor,
        *, return_mean: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if actions.shape[-1] != self.action_dim:
            raise ValueError("velocity exploration action must have four fields")
        next_hidden = self._next_hidden(observation, hidden)
        distribution = self._distribution(next_hidden)
        bounded = actions.clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
        raw = torch.atanh(bounded)
        result = (
            self._log_prob(distribution, raw, bounded),
            distribution.entropy().sum(dim=-1),
            next_hidden,
        )
        return (*result, torch.tanh(distribution.mean)) if return_mean else result

    def evaluate_sequence(
        self,
        observations: Dict[str, Tensor],
        initial_hidden: Tensor,
        actions: Tensor,
        episode_start: Tensor,
        *, return_means: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        hidden = initial_hidden
        log_probs, entropies, means = [], [], []
        for step in range(actions.shape[0]):
            hidden = hidden * (~episode_start[step]).unsqueeze(-1)
            current = {key: value[step] for key, value in observations.items()}
            if return_means:
                log_prob, entropy, hidden, mean = self.evaluate_actions(current, hidden, actions[step], return_mean=True)
                means.append(mean)
            else:
                log_prob, entropy, hidden = self.evaluate_actions(current, hidden, actions[step])
            log_probs.append(log_prob)
            entropies.append(entropy)
        result = (torch.stack(log_probs), torch.stack(entropies))
        return (*result, torch.stack(means)) if return_means else result


def make_velocity_actor(cfg):
    """Construct the actor specified by the saved observation/action contract."""
    from .learned_viewpoint import is_student_policy
    net, obs = cfg['network'], cfg['observation']
    kwargs = dict(depth_frame_stack=obs['depth_frame_stack'], map_channels=len(obs['local_map_channels']),
        ego_dim=obs['ego_dim'], task_dim=obs['task_dim'], neighbor_dim=obs['neighbor_dim'],
        attention_width=net['attention_width'], attention_heads=net['attention_heads'],
        attention_layers=net['attention_layers'], hidden_size=net['gru_hidden_size'],
        initial_log_std=net['initial_log_std'])
    kwargs['range_validity_and_age'] = obs.get('range_validity_and_age', False)
    kwargs['circular_azimuth'] = obs.get('range_encoder_version') == 'circular_azimuth_v2'
    if is_student_policy(cfg):
        from .student_viewpoint_policy import StudentViewpointVelocityActor
        return StudentViewpointVelocityActor(student_settings=cfg['student_viewpoint'], **kwargs)
    return VelocityExplorationActor(**kwargs)


class CentralizedTeamTransformerCritic(nn.Module):
    """Training-only critic attending over all agents in each independent world."""

    def __init__(
        self,
        agent_state_dim: int = 32,
        global_map_channels: int = 4,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
        privileged_agent_dim: int = 0,
        policy_memory_dim: int = 0,
    ) -> None:
        super().__init__()
        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_state_dim, width), nn.LayerNorm(width), nn.ELU()
        )
        self.global_map_encoder = LocalVoxelEncoder(global_map_channels, width)
        self.privileged_encoder = (nn.Sequential(nn.Linear(privileged_agent_dim, width), nn.LayerNorm(width), nn.ELU())
                                   if privileged_agent_dim else None)
        self.memory_encoder = (nn.Sequential(nn.Linear(policy_memory_dim,width), nn.LayerNorm(width), nn.ELU())
                               if policy_memory_dim else None)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.team_encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.value_head = nn.Sequential(
            nn.Linear(2 * width, width), nn.LayerNorm(width), nn.ELU(), nn.Linear(width, 1)
        )
        self.apply(_orthogonal_init)
        nn.init.orthogonal_(self.value_head[-1].weight, 1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, agent_state: Tensor, global_map: Tensor, agent_mask: Tensor | None = None,
                *, privileged_agent=None, policy_memory=None) -> Tensor:
        if agent_state.ndim != 3 or global_map.ndim != 5:
            raise ValueError("critic expects [world,agent,state] and [world,channel,z,y,x]")
        worlds, agents = agent_state.shape[:2]
        if global_map.shape[0] != worlds:
            raise ValueError("critic world dimensions differ")
        if agent_mask is None:
            agent_mask = torch.ones(worlds, agents, dtype=torch.bool, device=agent_state.device)
        if agent_mask.shape != (worlds, agents) or not agent_mask.any(dim=1).all():
            raise ValueError("every world must contain at least one valid critic agent")
        agent_tokens = self.agent_encoder(agent_state)
        if self.privileged_encoder is not None:
            if privileged_agent is None:
                raise ValueError('privileged critic is missing training state')
            agent_tokens = agent_tokens+self.privileged_encoder(privileged_agent.detach())
        if self.memory_encoder is not None:
            if policy_memory is None:
                raise ValueError('critic is missing pre-action policy memory')
            agent_tokens = agent_tokens+self.memory_encoder(policy_memory.detach())
        global_token = self.global_map_encoder(global_map).unsqueeze(1)
        tokens = torch.cat((global_token, agent_tokens), dim=1)
        padding = torch.cat(
            (torch.zeros(worlds, 1, dtype=torch.bool, device=agent_mask.device), ~agent_mask), dim=1
        )
        encoded = self.team_encoder(tokens, src_key_padding_mask=padding)
        global_encoded = encoded[:, :1].expand(-1, agents, -1)
        values = self.value_head(torch.cat((encoded[:, 1:], global_encoded), dim=-1)).squeeze(-1)
        return values.masked_fill(~agent_mask, 0.0)

