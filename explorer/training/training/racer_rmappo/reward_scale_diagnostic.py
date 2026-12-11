"""Value-unit conversion for a matched-rollout optimization diagnostic."""
from __future__ import annotations

import math
import torch


def rescale_rollout_units(batch, factor):
    factor = float(factor)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('reward-unit factor must be positive and finite')
    scaled = dict(batch)
    for key in ('rewards', 'values', 'advantages', 'returns'):
        scaled[key] = batch[key] * factor
    return scaled


def rescale_critic_head(critic, factor):
    factor = float(factor)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('reward-unit factor must be positive and finite')
    head = critic.value_head[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != 1:
        raise ValueError('expected a scalar linear critic output head')
    with torch.no_grad():
        head.weight.mul_(factor)
        if head.bias is not None:
            head.bias.mul_(factor)
