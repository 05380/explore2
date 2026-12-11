"""Optional training-only, confidence-masked supervision of policy means."""
import math
import hashlib
import json
from pathlib import Path

import torch


def validate_teacher_receipt(path, settings):
    """Require a matching full native teacher validation before guided PPO."""
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text())
    metrics = data.get('metrics', {})
    if not (data.get('schema') == 'observed_viewpoint_teacher_probe_v1' and data.get('passed')
            and data.get('ready_for_imitation') and data.get('source_unchanged')
            and data.get('steps', 0) >= 2400 and data.get('worlds', 0) >= 8
            and metrics.get('home_coverage', 0) > .060954206722090024):
        raise ValueError('teacher has not passed full 8-world/240s validation against the u28 baseline')
    source = Path(__file__).with_name('observed_viewpoint_teacher.py')
    expected = data.get('source_manifest', {}).get('training/racer_rmappo/observed_viewpoint_teacher.py')
    if expected != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('teacher source differs from the validated teacher')
    for key, value in settings.items():
        if key not in ('enabled', 'reward_enabled', 'imitation_enabled'):
            if data.get('teacher_settings', {}).get(key) != value:
                raise ValueError(f'teacher setting differs from native validation: {key}')
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                flight_model_contract=data['flight_model_contract'])


def imitation_coefficient(settings, agent_transitions, origin_transitions):
    if not settings.get('enabled', False) or not settings.get('imitation_enabled', True):
        return 0.
    initial = float(settings.get('imitation_initial_weight', .1))
    duration = int(settings.get('imitation_decay_transitions', 1000000))
    if not math.isfinite(initial) or initial < 0 or duration < 1:
        raise ValueError('invalid imitation weight or decay budget')
    elapsed = max(0, int(agent_transitions)-int(origin_transitions))
    return initial * max(0., 1.-elapsed/duration)


def masked_imitation_loss(deterministic_actions, expert_actions, confidence_mask):
    if deterministic_actions.shape != expert_actions.shape or expert_actions.shape != confidence_mask.shape:
        raise ValueError('imitation tensors must have equal shapes')
    if deterministic_actions.shape[-1] != 4:
        raise ValueError('imitation expects four normalized actions')
    mask = confidence_mask.to(torch.bool)
    target = torch.where(mask, expert_actions.detach(), deterministic_actions.detach())
    if not torch.isfinite(target).all() or (target[mask].abs() > 1.+1.e-6).any():
        raise ValueError('invalid expert action on a confident dimension')
    weights = mask.to(deterministic_actions.dtype)
    return ((deterministic_actions-target).square()*weights).sum()/weights.sum().clamp_min(1.)
