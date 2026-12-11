"""Clock regression checks runnable without Torch, CUDA, or Isaac."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'racer_rmappo' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


timing = load_module('velocity_timing')
audit_module = load_module('physics_timing')


class NativeTimingTests(unittest.TestCase):
    def test_both_rates_advance_exactly_one_simulated_second(self):
        for policy_hz, physics_hz in ((10, 120), (50, 150)):
            with self.subTest(policy_hz=policy_hz):
                cfg = dict(policy_hz=policy_hz, physics_hz=physics_hz)
                isaac = {'sim': {}, 'control': {}}
                timing.configure_native_timing(isaac, cfg)
                timing.validate_native_timing(isaac, cfg)
                steps = isaac['control']['physics_steps_per_action']
                audit = audit_module.PhysicsTimingAudit(isaac['sim']['physics_dt'], steps)
                for _ in range(policy_hz):
                    before = audit.snapshot()
                    for _ in range(steps):
                        audit.on_physics_step(audit.dt)
                        audit.controller_updates += 1
                        audit.force_applications += 1
                    audit.verify_action(before)
                self.assertEqual(audit.physics_steps, physics_hz)
                self.assertAlmostEqual(audit.physics_time_s, 1.)
                self.assertEqual(audit.verified_actions, policy_hz)

    def test_fractional_substeps_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'integer multiple'):
            timing.native_timing(dict(policy_hz=50, physics_hz=120))

    def test_invalid_rates_are_rejected(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                timing.native_timing(dict(policy_hz=value, physics_hz=150))

    def test_legacy_native_clock_cannot_silently_run_50_hz(self):
        isaac = {'control': {'control_hz': 10, 'physics_steps_per_action': 12},
                 'sim': {'physics_dt': 1/120, 'rendering_dt': .1}}
        with self.assertRaisesRegex(ValueError, 'differs'):
            timing.validate_native_timing(isaac, dict(policy_hz=50, physics_hz=150))

    def test_old_weights_cannot_resume_at_new_rate(self):
        old = {'timing': dict(policy_hz=10, physics_hz=120, map_fusion_hz=5, scheduler_hz=1)}
        timing.require_rate_compatibility(old, old)
        for key in old['timing']:
            new = {'timing': dict(old['timing'])}
            new['timing'][key] *= 5
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                timing.require_rate_compatibility(old, new)

    def test_configure_keeps_vehicle_limits(self):
        isaac = {'control': {'max_speed_mps': 2.}, 'sim': {'device': 'cuda:0'}}
        timing.configure_native_timing(isaac, dict(policy_hz=50, physics_hz=150))
        self.assertEqual(isaac['control']['max_speed_mps'], 2.)
        self.assertEqual(isaac['sim']['device'], 'cuda:0')
        self.assertEqual(isaac['control']['physics_steps_per_action'], 3)
        self.assertAlmostEqual(isaac['sim']['rendering_dt'], .02)


if __name__ == '__main__':
    unittest.main()
