"""Keep the policy clock and native physics stepping on the same time base."""

import math


def native_timing(timing):
    policy_hz = float(timing['policy_hz'])
    physics_hz = float(timing['physics_hz'])
    if not all(math.isfinite(v) and v > 0 for v in (policy_hz, physics_hz)):
        raise ValueError('policy_hz and physics_hz must be finite and positive')
    ratio = physics_hz / policy_hz
    substeps = round(ratio)
    if substeps < 1 or not math.isclose(ratio, substeps, rel_tol=0., abs_tol=1.e-9):
        raise ValueError('physics_hz must be an integer multiple of policy_hz')
    return dict(control_hz=policy_hz, physics_steps_per_action=substeps,
                physics_dt=1. / physics_hz, rendering_dt=1. / policy_hz)


def configure_native_timing(isaac, timing):
    values = native_timing(timing)
    for key in ('control_hz', 'physics_steps_per_action'):
        isaac['control'][key] = values[key]
    for key in ('physics_dt', 'rendering_dt'):
        isaac['sim'][key] = values[key]


def validate_native_timing(isaac, timing):
    expected = native_timing(timing)
    for section, keys in (('control', ('control_hz', 'physics_steps_per_action')),
                          ('sim', ('physics_dt', 'rendering_dt'))):
        for key in keys:
            if not math.isclose(float(isaac[section][key]), expected[key],
                                rel_tol=1.e-9, abs_tol=1.e-12):
                raise ValueError(f'native {section}.{key} differs from experiment timing')


def require_rate_compatibility(saved_config, runtime_config):
    for key in ('policy_hz', 'physics_hz', 'map_fusion_hz', 'scheduler_hz'):
        if saved_config['timing'].get(key) != runtime_config['timing'].get(key):
            raise ValueError(f'checkpoint/runtime {key} differs; use explicit weights-only '
                             'initialization and retrain before evaluation at a new rate')
