"""Evaluation-only retirement and region ownership after individual failures.

The policy width and coverage denominator stay unchanged. Failed bodies are
removed to isolated parking poses, not simulated as wreckage obstacles.
"""
from __future__ import annotations

import torch

from .gpu_exploration_map import ResponsibilityScheduler


class SurvivorState:
    def __init__(self, worlds, agents, *, device):
        self.alive = torch.ones(worlds, agents, dtype=torch.bool, device=device)
        self.failed_state = torch.zeros(worlds, agents, 13, device=device)
        self.failed_state[..., 3] = 1.
        self.failure_time_s = torch.full((worlds, agents), -1., device=device)
        self.collision_lost = torch.zeros_like(self.alive)
        self.bounds_lost = torch.zeros_like(self.alive)
        self.new_collision = torch.zeros_like(self.alive)
        self.new_bounds = torch.zeros_like(self.alive)
        self.failure_peer_distance = torch.full((worlds, agents), 1.e6, device=device)
        self.elapsed_s = torch.zeros(worlds, device=device)

    @property
    def newly_failed(self):
        return self.new_collision | self.new_bounds

    def begin_step(self):
        self.new_collision.zero_()
        self.new_bounds.zero_()

    def record(self, collision, out_of_bounds, local_state):
        new_collision = collision & self.alive
        new_bounds = out_of_bounds & self.alive
        new = new_collision | new_bounds
        if not bool(new.any()):
            return new
        relative = local_state[:, :, None, :3] - local_state[:, None, :, :3]
        distance = torch.linalg.vector_norm(relative, dim=-1)
        pair = self.alive[:, :, None] & self.alive[:, None, :]
        diagonal = torch.eye(self.alive.shape[1], dtype=torch.bool, device=self.alive.device)[None]
        nearest = distance.masked_fill(~pair | diagonal, 1.e6).amin(-1)
        self.failure_peer_distance[new] = nearest[new]
        self.failed_state[new] = local_state[new]
        self.failure_time_s[new] = self.elapsed_s[:, None].expand_as(self.failure_time_s)[new]
        self.new_collision |= new_collision
        self.new_bounds |= new_bounds
        self.collision_lost |= new_collision
        self.bounds_lost |= new_bounds
        self.alive[new] = False
        return new

    def reset_indices(self, ids):
        self.alive[ids] = True
        self.failure_time_s[ids] = -1.
        for value in (self.collision_lost, self.bounds_lost, self.new_collision, self.new_bounds):
            value[ids] = False


class SurvivorScheduler(ResponsibilityScheduler):
    """Reassign orphan ownership; PPO still chooses every pose and velocity."""
    def __init__(self, original, survivors):
        super().__init__(original.worlds, original.agents, original.completion_threshold,
                         original.region_centers_xy, device=original.device)
        self.survivors = survivors
        self.home_region.copy_(original.home_region)
        self.active_region.copy_(original.active_region)
        self.supporting.copy_(original.supporting)
        self.region_owner = self.home_region.clone()

    def reset_indices(self, ids):
        super().reset_indices(ids)
        self.region_owner[ids] = self.home_region[ids]

    def update(self, coverage, positions_local):
        if bool(self.survivors.alive.all()):
            return super().update(coverage, positions_local)
        incomplete = coverage < self.completion_threshold
        for w in range(self.worlds):
            live = torch.nonzero(self.survivors.alive[w], as_tuple=True)[0]
            if not live.numel():
                self.region_owner[w] = -1
                continue
            for region in range(self.agents):
                owner = int(self.region_owner[w, region])
                if owner < 0 or not bool(self.survivors.alive[w, owner]):
                    distances = (positions_local[w, live, :2] - self.region_centers_xy[region]).norm(dim=-1)
                    self.region_owner[w, region] = live[distances.argmin()]
            for a in live.tolist():
                owned = incomplete[w] & (self.region_owner[w] == a)
                candidates = torch.nonzero(owned, as_tuple=True)[0]
                active = int(self.active_region[w, a])
                if bool(owned[active]):
                    continue  # Finish the current owned region before its extra region.
                if not candidates.numel():
                    candidates = torch.nonzero(incomplete[w], as_tuple=True)[0]
                if candidates.numel():
                    distances = (self.region_centers_xy[candidates] - positions_local[w, a, :2]).norm(dim=-1)
                    self.active_region[w, a] = candidates[(distances + 10.*coverage[w, candidates]).argmin()]
                self.supporting[w, a] = self.active_region[w, a] != self.home_region[w, a]
        return self.active_region.clone()


def enable_survivor_evaluation(backend):
    if getattr(backend, 'training_mode', False):
        raise ValueError('survivor retirement is an explicit evaluation protocol, not training')
    if backend.num_worlds != 1:
        raise ValueError('survivor evaluation requires one first-mission world')
    state = SurvivorState(backend.num_worlds, backend.num_agents, device=backend.device)
    backend.survivors = state
    backend.probe.survivors = state
    backend.scheduler = SurvivorScheduler(backend.scheduler, state)
    backend.observations.scheduler = backend.scheduler
    backend.observations.agent_alive = state.alive
    if backend.patch_cleanup is not None:
        backend.patch_cleanup.agent_alive = state.alive
    return state
