"""Yaw feedforward, frame convention, legacy equivalence and swarm shapes."""
from copy import deepcopy
import math

import pytest
import torch

from racer_rmappo.flight_model import (
    MappingFlightController, advance_yaw_reference, flight_model_contract,
)
from racer_rmappo.su17.px4_velocity_controller import PX4VelocityController
from racer_rmappo.su17.tensor_math import quat_rotate_inverse
from test_su17_flight_model import config, params, states


def candidate():
    cfg = config()
    cfg["drone"]["yaw_control"] = dict(version="rate_feedforward_v1", attitude_gain=.15,
                                       angular_rate_gain=.65, heading_error_limit_deg=20.)
    return cfg


def test_yaw_reference_wraps_clamps_and_does_not_accumulate_windup():
    heading = torch.tensor([3.1, -3.1, 0.])
    rate = torch.tensor([1., -1., 1.])
    reference = heading.clone()
    for _ in range(1200):
        reference = advance_yaw_reference(reference, rate, heading, 1/120, math.radians(20))
    error = torch.atan2((reference-heading).sin(), (reference-heading).cos())
    torch.testing.assert_close(error, rate.sign()*math.radians(20), atol=5e-7, rtol=0)
    held = advance_yaw_reference(reference, torch.zeros(3), heading, 1/120, math.radians(20))
    torch.testing.assert_close(held, reference)


def test_feedforward_cancels_rate_damping_in_world_frame_including_tilt():
    control = PX4VelocityController(9.81, params())
    state = states(2, 3)
    # Roll 0.2 rad means world-Z reference has nonzero body Y and Z rates.
    state[..., 3] = math.cos(.1)
    state[..., 4] = math.sin(.1)
    rates = torch.tensor([[[.4], [-.6], [1.]], [[-.4], [.6], [-1.]]])
    spinning = state.clone()
    spinning[..., 12] = rates[..., 0]
    quiet = control.compute(state, target_yaw=torch.zeros(2, 3, 1))
    tracking = control.compute(spinning, target_yaw=torch.zeros(2, 3, 1), target_yaw_rate=rates)
    torch.testing.assert_close(tracking, quiet, rtol=0, atol=2e-7)
    legacy = control.compute(spinning, target_yaw=torch.zeros(2, 3, 1))
    assert (legacy - quiet).abs().max() > .01
    body = spinning.clone()
    body[..., 10:13] = quat_rotate_inverse(spinning[..., 3:7].reshape(-1, 4),
                                         spinning[..., 10:13].reshape(-1, 3)).reshape(2, 3, 3)
    torch.testing.assert_close(control.compute(body, target_yaw_rate=rates, body_rate=True), tracking,
                               rtol=0, atol=2e-7)


def test_candidate_controls_all_16_agents_and_flat_shapes_with_distinct_rates():
    for shape in ((2, 16), (1, 3), (3, 1)):
        batched = MappingFlightController(candidate(), params(), shape)
        flat = MappingFlightController(candidate(), params(), shape)
        state = states(*shape)
        rates = torch.linspace(-1, 1, math.prod(shape)).reshape(*shape, 1)
        expected = batched(state, target_vel=torch.zeros(*shape, 3), target_yaw_rate=rates)
        actual = flat(state.reshape(-1, 13), target_vel=torch.zeros(math.prod(shape), 3),
                      target_yaw_rate=rates.reshape(-1))
        torch.testing.assert_close(actual.reshape(*shape, 4), expected, rtol=0, atol=0)
        assert expected[..., 0].std() > .01


def test_legacy_ignores_rate_argument_and_candidate_hover_preserves_translation():
    baseline_cfg = config()
    baseline_cfg["drone"]["yaw_control"] = {"version": "heading_only_v1"}
    state = states()
    baseline = MappingFlightController(baseline_cfg, params(), (2, 3))
    twin = MappingFlightController(baseline_cfg, params(), (2, 3))
    actual = MappingFlightController(candidate(), params(), (2, 3))
    # Pure forward acceleration has no geometric yaw attitude error. Combined
    # roll/pitch can change the yaw moment even with a zero yaw-rate command.
    velocity = torch.zeros(2, 3, 3)
    velocity[..., 0] = .1
    legacy = baseline(state, target_vel=velocity, target_yaw_rate=torch.ones(2, 3, 1))
    torch.testing.assert_close(legacy, twin(state, target_vel=velocity), rtol=0, atol=0)
    torch.testing.assert_close(legacy, actual(state, target_vel=velocity, target_yaw_rate=torch.zeros(2, 3, 1)),
                               rtol=0, atol=0)
    for name in ("integral", "filtered_acceleration", "filtered_feedforward"):
        torch.testing.assert_close(getattr(baseline.inner.pid,name), getattr(actual.inner.pid,name), rtol=0, atol=0)


def test_flight_contract_identifies_yaw_variant_and_source_changes():
    cfg = candidate()
    original = flight_model_contract(cfg)
    changed = deepcopy(cfg)
    changed["drone"]["yaw_control"]["angular_rate_gain"] = .7
    assert original != flight_model_contract(changed)
    assert len(original["implementation_sha256"]) == 8
    assert all(len(value) == 64 for value in original["implementation_sha256"].values())


@pytest.mark.parametrize("key,value", [("attitude_gain", 0), ("angular_rate_gain", float("nan")),
                                       ("heading_error_limit_deg", 180)])
def test_invalid_yaw_tuning_is_rejected(key, value):
    cfg = candidate()
    cfg["drone"]["yaw_control"][key] = value
    with pytest.raises(ValueError):
        MappingFlightController(cfg, params(), (2, 3))
