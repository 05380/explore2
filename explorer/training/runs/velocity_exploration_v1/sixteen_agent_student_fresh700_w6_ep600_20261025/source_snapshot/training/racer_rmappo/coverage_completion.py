"""Independent, bounded cleanup after a mission reaches its coverage target.

These evaluation-reference quantities affect rewards and termination only;
they must not be included in the decentralized actor observation.
"""
from __future__ import annotations

import math

import torch


def coverage_milestone_settings(reward, *, target=None):
    """Validate intermediate team-volume bonuses independently of completion."""
    items = reward.get('team_coverage_milestones', [])
    if not isinstance(items, (list, tuple)):
        raise ValueError('coverage milestones must be an ordered list')
    result = []
    previous = 0.
    ceiling = 1. if target is None else float(target)
    for item in items:
        if not isinstance(item, dict) or set(item) != {'coverage', 'reward'}:
            raise ValueError('coverage milestones require coverage and reward fields')
        threshold, bonus = float(item['coverage']), float(item['reward'])
        if (not math.isfinite(threshold) or not previous < threshold < ceiling or
                not math.isfinite(bonus) or bonus <= 0.):
            raise ValueError('coverage milestones must increase below the target and have positive finite rewards')
        result.append((threshold, bonus))
        previous = threshold
    return result


class FirstCoverageMilestones:
    """Per-world, per-episode ledger: oscillations and unsafe crossings cannot pay twice."""

    def __init__(self, worlds, thresholds, *, device='cpu'):
        values = list(thresholds)
        if worlds < 1 or not values or any(
                not math.isfinite(v) or not 0. < v < 1. for v in values) or values != sorted(set(values)):
            raise ValueError('positive worlds and increasing coverage milestone thresholds required')
        self.thresholds = torch.tensor(values, dtype=torch.float32, device=device)
        self.awarded = torch.zeros(worlds, len(values), dtype=torch.bool, device=device)

    def reset_indices(self, ids):
        self.awarded[ids] = False

    def advance(self, coverage, healthy):
        coverage = torch.as_tensor(coverage, dtype=self.thresholds.dtype, device=self.thresholds.device)
        healthy = torch.as_tensor(healthy, dtype=torch.bool, device=self.thresholds.device)
        if coverage.shape != self.awarded.shape[:1] or healthy.shape != coverage.shape:
            raise ValueError('coverage milestone inputs must have one value per world')
        first = (coverage[:, None] >= self.thresholds) & healthy[:, None] & ~self.awarded
        self.awarded |= first
        return first


class CoverageCompletion:
    def __init__(self, worlds, target, settings, *, device="cpu"):
        self.target = float(target)
        self.cfg = dict(settings)
        self.mode = self.cfg.get("mode", "immediate")
        if self.mode not in ("immediate", "bounded_cleanup"):
            raise ValueError("unknown coverage completion mode")
        if not 0 < self.target <= 1:
            raise ValueError("coverage target must be in (0,1]")
        if self.mode == "bounded_cleanup":
            for key in ("cleanup_seconds", "stagnation_seconds", "progress_fraction"):
                value = float(self.cfg[key])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"completion.{key} must be positive and finite")
            if self.target == 1:
                raise ValueError("bounded cleanup requires a target below 100%")
            if type(self.cfg.get('task_aware',False)) is not bool:
                raise ValueError('completion.task_aware must be boolean')
            if self.cfg.get('task_aware',False):
                limit=float(self.cfg.get('task_cleanup_seconds',0.))
                if not math.isfinite(limit) or limit<float(self.cfg['cleanup_seconds']):
                    raise ValueError('completion task cleanup must be finite and >= ordinary cleanup')
        self.first_target_s = torch.full((worlds,), -1., device=device)
        self.last_progress_s = torch.full((worlds,), -1., device=device)
        self.progress_anchor = torch.zeros(worlds, device=device)

    def reset_indices(self, ids):
        self.first_target_s[ids] = -1.
        self.last_progress_s[ids] = -1.
        self.progress_anchor[ids] = 0.

    def advance(self, coverage, elapsed_s, healthy, deadline, *, cleanup_active=None):
        coverage = torch.as_tensor(coverage, device=self.first_target_s.device)
        eligible = (coverage >= self.target) & healthy
        first = eligible & (self.first_target_s < 0)
        self.first_target_s[first] = elapsed_s[first]
        self.last_progress_s[first] = elapsed_s[first]
        self.progress_anchor[first] = coverage[first]
        if self.mode == "immediate":
            return dict(first_target=first, success=eligible,
                        quality=torch.zeros_like(coverage), finish_code=eligible.long())

        active = self.first_target_s >= 0
        progressed = active & healthy & (coverage >= self.progress_anchor + float(self.cfg["progress_fraction"]))
        self.last_progress_s[progressed] = elapsed_s[progressed]
        self.progress_anchor[progressed] = coverage[progressed]
        full = coverage >= 1.0
        cleanup_expired = active & (elapsed_s - self.first_target_s >= float(self.cfg["cleanup_seconds"]))
        if self.cfg.get('task_aware',False):
            if cleanup_active is None:
                raise ValueError('task-aware completion requires observed-map cleanup state')
            cleanup_active=torch.as_tensor(cleanup_active,device=coverage.device,dtype=torch.bool)
            if cleanup_active.shape!=coverage.shape:
                raise ValueError('cleanup_active must have one value per world')
            hard_limit=elapsed_s-self.first_target_s>=float(self.cfg['task_cleanup_seconds'])
            protected=active&healthy&cleanup_active&~hard_limit
            # Genuine bounded route/observation progress is maintained by the
            # observed-map task manager; no target-switch or per-step reward.
            self.last_progress_s[protected]=elapsed_s[protected]
            cleanup_expired=(cleanup_expired&~protected)|hard_limit
        stalled = active & (elapsed_s - self.last_progress_s >= float(self.cfg["stagnation_seconds"]))
        success = eligible & (full | cleanup_expired | stalled | deadline)
        quality = ((coverage - self.target) / (1 - self.target)).clamp(0., 1.) * success
        # 0=running/failure, 1=full, 2=cleanup limit, 3=no progress, 4=episode deadline.
        code = torch.zeros_like(coverage, dtype=torch.long)
        for mask, value in ((deadline, 4), (stalled, 3), (cleanup_expired, 2), (full, 1)):
            code[success & mask] = value
        return dict(first_target=first, success=success, quality=quality, finish_code=code)
