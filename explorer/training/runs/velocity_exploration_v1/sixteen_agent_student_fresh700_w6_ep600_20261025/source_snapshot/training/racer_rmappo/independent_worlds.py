"""Independent episode/reset bookkeeping for vectorized swarm worlds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import torch
from torch import Tensor


class ResettableWorldComponent(Protocol):
    def reset_indices(self, world_ids: list[int]) -> object: ...


def normalize_world_ids(world_ids: Iterable[int], num_worlds: int) -> list[int]:
    ids = [int(value) for value in world_ids]
    if len(ids) != len(set(ids)) or any(value < 0 or value >= num_worlds for value in ids):
        raise ValueError("world ids must be unique and in range")
    return ids


@dataclass
class IndependentWorldEpisodes:
    """Track team episodes without imposing a joint reset barrier.

    One world contains one cooperating swarm, so all agents in a done world
    reset together.  A different world is an independent rollout and keeps its
    state, recurrent memory and episode clock.
    """

    num_worlds: int
    agents_per_world: int
    episode_steps: int
    device: torch.device | str = "cpu"

    def __post_init__(self) -> None:
        if min(self.num_worlds, self.agents_per_world, self.episode_steps) < 1:
            raise ValueError("world, agent and episode sizes must be positive")
        self.device = torch.device(self.device)
        self.steps = torch.zeros(self.num_worlds, dtype=torch.long, device=self.device)
        self.episode_ids = torch.zeros(self.num_worlds, dtype=torch.long, device=self.device)

    def advance(self, terminated: Tensor | None = None) -> tuple[Tensor, Tensor]:
        self.steps += 1
        if terminated is None:
            terminated = torch.zeros(self.num_worlds, dtype=torch.bool, device=self.device)
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)
        if terminated.shape != (self.num_worlds,):
            raise ValueError("terminated must contain one flag per world")
        truncated = self.steps >= self.episode_steps
        return terminated, truncated & ~terminated

    def reset_indices(self, world_ids: Iterable[int]) -> Tensor:
        ids = normalize_world_ids(world_ids, self.num_worlds)
        episode_start = torch.zeros(
            self.num_worlds, self.agents_per_world, dtype=torch.bool, device=self.device
        )
        if ids:
            index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            self.steps[index] = 0
            self.episode_ids[index] += 1
            episode_start[index] = True
        return episode_start

    def reset_done(
        self,
        terminated: Tensor,
        truncated: Tensor,
        components: Iterable[ResettableWorldComponent],
    ) -> tuple[list[int], Tensor]:
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)
        truncated = torch.as_tensor(truncated, dtype=torch.bool, device=self.device)
        if terminated.shape != (self.num_worlds,) or truncated.shape != (self.num_worlds,):
            raise ValueError("done flags must contain one value per world")
        ids = torch.nonzero(terminated | truncated, as_tuple=True)[0].tolist()
        for component in components:
            component.reset_indices(ids)
        return ids, self.reset_indices(ids)

    @staticmethod
    def clear_recurrent_state(hidden: Tensor, episode_start: Tensor) -> Tensor:
        if hidden.shape[:2] != episode_start.shape:
            raise ValueError("hidden state and episode-start masks differ")
        return hidden * (~episode_start).unsqueeze(-1)


class PerWorldSensorHistory:
    """Episode-local camera/map input state with selective invalidation."""

    def __init__(
        self,
        num_worlds: int,
        agents_per_world: int,
        frame_stack: int,
        height: int,
        width: int,
        *,
        device: torch.device | str,
    ) -> None:
        self.num_worlds = int(num_worlds)
        self.depth = torch.zeros(
            num_worlds,
            agents_per_world,
            frame_stack,
            height,
            width,
            device=device,
        )
        self.ready = torch.zeros(num_worlds, dtype=torch.bool, device=device)
        self.map_epoch = torch.zeros(num_worlds, dtype=torch.long, device=device)

    def reset_indices(self, world_ids: Iterable[int]) -> None:
        ids = normalize_world_ids(world_ids, self.num_worlds)
        if not ids:
            return
        index = torch.as_tensor(ids, dtype=torch.long, device=self.depth.device)
        self.depth[index] = 0.0
        self.ready[index] = False
        self.map_epoch[index] += 1

    def append(self, newest: Tensor, valid_worlds: Tensor | None = None) -> None:
        if newest.shape != (*self.depth.shape[:2], 1, *self.depth.shape[-2:]):
            raise ValueError("new depth frame has the wrong shape")
        if valid_worlds is None:
            valid_worlds = torch.ones(self.num_worlds, dtype=torch.bool, device=self.depth.device)
        valid_worlds = torch.as_tensor(valid_worlds, dtype=torch.bool, device=self.depth.device)
        if valid_worlds.shape != (self.num_worlds,):
            raise ValueError("valid_worlds must contain one flag per world")
        index = torch.nonzero(valid_worlds, as_tuple=True)[0]
        if len(index):
            self.depth[index] = torch.cat((self.depth[index, :, 1:], newest[index]), dim=2)
            self.ready[index] = True

