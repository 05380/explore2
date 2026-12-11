"""2026-10-16: controller/motor equivalence and multi-world reset regression."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer_rmappo.flight_model import MappingFlightController, PARAMETERS, local_collision_size
from racer_rmappo.su17.px4_velocity_controller import PX4VelocityController
from racer_rmappo.su17.velocity_pid import VelocityPIDConfig, VelocityPIDController
from racer_rmappo.su17.rotor_group import RotorGroup


def config():
    return yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/isaac_single.yaml").read_text())


def params():
    return yaml.safe_load(PARAMETERS.read_text())


def states(worlds=2, drones=3):
    value = torch.zeros(worlds, drones, 13)
    value[..., 3] = 1
    return value


def test_mapping_velocity_matches_1v1_for_all_agents_over_time():
    cfg = config()
    cfg["drone"]["yaw_control"] = {"version": "heading_only_v1"}
    actual = MappingFlightController(cfg, params(), (2, 3))
    raw = deepcopy(cfg["drone"]["controller"])
    raw.pop("position_gain")
    raw["controlled_drone_indices"] = (0, 1, 2)
    expected = VelocityPIDController(PX4VelocityController(9.81, params()), dt=1/120,
                                     config=VelocityPIDConfig.from_mapping(raw))
    state = states()
    generator = torch.Generator().manual_seed(710)
    previous = torch.zeros(2, 3, 3)
    for _ in range(100):
        velocity = previous + torch.randn(2, 3, 3, generator=generator) * .005
        state[..., 7:10] += torch.randn(2, 3, 3, generator=generator) * .003
        yaw = torch.randn(2, 3, 1, generator=generator) * .1
        truth = expected.compute(state, target_vel=velocity,
                                 target_acc=(velocity-previous)/(1/120), target_yaw=yaw)
        result = actual(state, target_vel=velocity, target_yaw=yaw)
        torch.testing.assert_close(result, truth, rtol=0, atol=0)
        previous = velocity.clone()
    assert actual.inner.pid.integral.abs().sum(-1).gt(0).all()


def test_partial_reset_clears_only_selected_world_pid_and_setpoint():
    control = MappingFlightController(config(), params(), (3, 2))
    state = states(3, 2)
    velocity = torch.full((3, 2, 3), .2)
    for _ in range(12):
        control(state, target_vel=velocity, target_yaw=torch.zeros(3, 2, 1))
    before = {name: getattr(control.inner.pid, name).clone() for name in (
        "integral", "previous_velocity", "filtered_acceleration", "filtered_feedforward", "initialized")}
    control.reset(torch.tensor([1]))
    for name, original in before.items():
        after = getattr(control.inner.pid, name)
        assert not after[1].any()
        assert torch.equal(after[[0, 2]], original[[0, 2]])
    assert not control.previous_setpoint[1].any()
    assert control.previous_setpoint[[0, 2]].eq(.2).all()


def test_flat_shared_swarm_and_vector_world_shapes_match_batched_control():
    cfg = config()
    for shape in ((1, 3), (3, 1)):
        flat = MappingFlightController(cfg, params(), shape)
        batch = MappingFlightController(cfg, params(), shape)
        state = states(*shape)
        velocity = torch.full((*shape, 3), .1)
        a = flat(state.reshape(-1, 13), target_vel=velocity.reshape(-1, 3), target_yaw=torch.zeros(3))
        b = batch(state, target_vel=velocity, target_yaw=torch.zeros(*shape, 1))
        torch.testing.assert_close(a, b.reshape(3, 4), rtol=0, atol=0)


def test_motor_time_response_and_hover_wrench_use_su17_parameters():
    p = params()
    rotor = RotorGroup(p["rotor_configuration"], 1/120)
    thrust, _ = rotor(torch.ones(4))
    expected_speed = 1 - torch.exp(torch.tensor(-(1/120)/.08))
    torch.testing.assert_close(thrust, rotor.KF * expected_speed.square())
    command = PX4VelocityController(9.81, p).compute(states(1, 1), target_yaw=torch.zeros(1,1,1))[0,0]
    force = (command+1)/2*rotor.KF
    arms = torch.tensor(p["rotor_configuration"]["arm_lengths"])
    angles = torch.tensor(p["rotor_configuration"]["rotor_angles"])
    torque = torch.stack(((force*arms*angles.sin()).sum(), (-force*arms*angles.cos()).sum(),
                         (force*(-rotor.directions)*rotor.KM/rotor.KF).sum()))
    assert force.sum().item() == pytest.approx(p["mass"]*9.81, abs=1e-4)
    assert torque.abs().max().item() < 1e-5


def test_zero_velocity_does_not_add_position_feedback_and_trajectory_does():
    cfg = config()
    direct = MappingFlightController(cfg, params(), (1, 1))
    track = MappingFlightController(cfg, params(), (1, 1))
    state = states(1, 1)
    state[..., 0] = 4
    hover = direct(state, target_vel=torch.zeros(3))
    correcting = track(state, target_pos=torch.zeros(3), target_vel=torch.zeros(3))
    assert not torch.equal(hover, correcting)
    assert track.previous_setpoint.norm().item() <= cfg["control"]["max_acceleration_mps2"]/120 + 1e-6


def test_mapping_limits_and_metric_envelope_remain_unchanged():
    cfg = config()
    assert cfg["control"]["max_speed_mps"] == 2
    assert cfg["control"]["max_acceleration_mps2"] == 2
    assert cfg["control"]["control_hz"] == 20
    assert cfg["control"]["physics_steps_per_action"] == 6
    class Drone:
        geometry_scale = .16/.255539
    local = local_collision_size(Drone(), [.4, .5, .25])
    assert [value*Drone.geometry_scale for value in local] == pytest.approx([.4,.5,.25])
