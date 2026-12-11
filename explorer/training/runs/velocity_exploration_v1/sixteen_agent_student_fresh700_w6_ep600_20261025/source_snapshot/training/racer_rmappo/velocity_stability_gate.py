"""Matched learning-rate forks and conservative mission-level review."""
from __future__ import annotations

from copy import deepcopy
import math

from .velocity_long_run import long_run_learning_rate

BRANCH_SCALES = {"original_lr": 1.0, "reduced_lr": 0.2}
VALIDATION_SEEDS = (20261020, 20261021, 20261022)
EXTRA_SEEDS = (20361031, 20361032)


def saved_boundary_ready(progress, *, driver_is_alive, expected=1000):
    if progress['status'] == 'failed':
        raise RuntimeError('legacy job failed; preserve outputs and review manually')
    if not driver_is_alive and progress['status'] == 'running':
        raise RuntimeError('legacy driver exited without a saved stop receipt')
    if driver_is_alive or progress['status'] == 'running':
        return False
    if progress['status'] != 'stopped_by_request' or progress.get('saved_additional_updates') != expected:
        raise RuntimeError('legacy run did not stop at the expected clean checkpoint boundary')
    return True


def branch_config(source, *, scale, updates, source_transitions, output_dir, seed=1):
    if not math.isfinite(scale) or not 0 < scale <= 1 or not 1 <= updates <= 20:
        raise ValueError("finite 1--20-update gate and positive LR multiplier required")
    cfg = deepcopy(source)
    if cfg['ppo']['learning_rate_schedule'] != 'long_run_warmup_cosine':
        raise ValueError("preserve the source's physical learning-rate schedule")
    if cfg['mapping'].get('evaluation_coverage_metric') != 'explorable_free_volume_v1':
        raise ValueError("3D volume checkpoint required")
    if cfg['mapping']['team_completion_coverage'] != .9 or cfg['timing']['episode_seconds'] != 1200:
        raise ValueError("retain 90% and 1200 seconds")
    if cfg['ppo']['update_epochs'] != 4 or cfg['scenario']['agents_per_world'] != 3:
        raise ValueError("retain epoch=4 and three agents")
    cfg['ppo']['learning_rate'] *= scale
    for key in ('start_lr', 'peak_lr', 'minimum_lr'):
        cfg['ppo']['long_run_schedule'][key] *= scale
    batch = cfg['parallelism']['initial_worlds'] * 3 * cfg['ppo']['num_steps']
    cfg['training'].update(total_agent_transitions=source_transitions + updates * batch,
                           output_dir=str(output_dir), seed=seed, checkpoint_interval_updates=10)
    return cfg


def verify_pair(configs):
    normalized = []
    for name, scale in BRANCH_SCALES.items():
        cfg = deepcopy(configs[name])
        cfg['training'].pop('output_dir')
        cfg.pop('_config_path', None)  # Loader provenance, not a policy setting.
        cfg['ppo']['learning_rate'] /= scale
        for key in ('start_lr', 'peak_lr', 'minimum_lr'):
            cfg['ppo']['long_run_schedule'][key] /= scale
        normalized.append(cfg)
    # Floating-point scaling is compared numerically only in LR fields.
    left, right = normalized
    for key in ('learning_rate',):
        if not math.isclose(left['ppo'][key], right['ppo'][key], rel_tol=1e-12):
            raise ValueError('paired learning-rate amplitudes differ unexpectedly')
        right['ppo'][key] = left['ppo'][key]
    for key in ('start_lr', 'peak_lr', 'minimum_lr'):
        if not math.isclose(left['ppo']['long_run_schedule'][key], right['ppo']['long_run_schedule'][key], rel_tol=1e-12):
            raise ValueError('paired learning-rate schedule differs unexpectedly')
        right['ppo']['long_run_schedule'][key] = left['ppo']['long_run_schedule'][key]
    if left != right:
        raise ValueError('paired configs differ outside learning rate and output directory')
    return True


def same_state(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_state(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(same_state(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def verify_loaded_start(source, actual, config):
    checks = {key: same_state(source[key], actual[key]) for key in
              ('actor', 'critic', 'update_index', 'agent_transitions', 'flight_model_contract')}
    checks['adam_moments_and_steps'] = same_state(source['optimizer']['state'], actual['optimizer']['state'])
    groups_before = deepcopy(source['optimizer']['param_groups'])
    groups_after = deepcopy(actual['optimizer']['param_groups'])
    expected = long_run_learning_rate(config['ppo'], source['update_index'])
    checks['active_lr_before_first_update'] = all(math.isclose(g['lr'], expected, rel_tol=1e-12) for g in groups_after)
    for group in groups_before + groups_after:
        group.pop('lr')
    checks['other_adam_settings'] = same_state(groups_before, groups_after)
    if not all(checks.values()):
        raise ValueError(f'actual starting learner differs from matched source: {checks}')
    return checks


def mission_summary(reports):
    from .velocity_long_run import aggregate_single_missions
    return aggregate_single_missions(reports)


def qualifies(summary, source, *, tolerance=.002):
    """Reject a crash regardless of coverage or surviving-mission success."""
    return (summary['collision_missions'] == 0 and summary['out_of_bounds_missions'] == 0
            and summary['final_coverage_mean'] >= source['final_coverage_mean'] - tolerance
            and summary['success_rate'] >= source['success_rate'])
