"""Bounded late-mission reward weighting; never a payment for standing still."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch


def coverage_information_gain_settings(reward):
    settings = reward.get('information_gain_coverage_ramp')
    if settings is None:
        return None
    fields = {'version', 'start_coverage', 'full_coverage', 'max_multiplier'}
    if not isinstance(settings, Mapping) or set(settings) != fields:
        raise ValueError('information gain coverage ramp requires version, start/full coverage and max multiplier')
    if settings['version'] != 'team_free_volume_before_linear_v1':
        raise ValueError('unsupported information gain coverage ramp version')
    start, full, maximum = (float(settings[key]) for key in
                            ('start_coverage', 'full_coverage', 'max_multiplier'))
    if (not all(math.isfinite(v) for v in (start, full, maximum)) or
            not 0. <= start < full <= 1. or maximum < 1.):
        raise ValueError('information gain coverage ramp requires ordered fractions and finite multiplier >= 1')
    return start, full, maximum


def coverage_information_gain_multiplier(coverage_before, settings):
    """One multiplier per world; only pre-observation coverage is eligible.

    This has no episode state. Map reset supplies the new world's coverage,
    and the mapper's existing first-FREE ledger still controls novelty.
    """
    start, full, maximum = settings
    progress = ((coverage_before - start) / (full - start)).clamp(0., 1.)
    return 1. + (maximum - 1.) * progress


def late_information_gain_bonus(base_before_cap, coverage_before, settings, cap, healthy_world):
    """Return only the extra gain, with the combined information cap preserved."""
    if base_before_cap.ndim != 2 or coverage_before.shape != base_before_cap.shape[:1]:
        raise ValueError('information gain coverage ramp requires one pre-observation coverage per world')
    multiplier = coverage_information_gain_multiplier(coverage_before, settings)
    base = base_before_cap.clamp(max=cap)
    boosted = (base_before_cap * multiplier[:, None]).clamp(max=cap)
    return torch.where(healthy_world[:, None], boosted - base, torch.zeros_like(base))
