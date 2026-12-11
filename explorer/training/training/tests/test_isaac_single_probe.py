from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

TRAINING_PACKAGE = Path(__file__).resolve().parents[1]
if str(TRAINING_PACKAGE) not in sys.path:
    sys.path.insert(0, str(TRAINING_PACKAGE))

from racer_rmappo.isaac_single_env import (
    limit_vector_change,
    limit_velocity_for_braking_distance,
    limit_velocity_command,
    validate_probe_config,
    yaw_local_velocity_to_world,
)
from racer_rmappo.d455m_sensor import (
    depth_to_normalized_inverse,
    resize_inverse_depth_for_actor,
    summarize_depth,
    validate_d455m_config,
)


def test_velocity_command_limiter_preserves_direction_and_clamps_yaw():
    command = torch.tensor([3.0, 4.0, 0.0, 2.5])
    original = command.clone()
    limited = limit_velocity_command(command, 2.0, 1.0)

    assert torch.equal(command, original)
    assert limited[:3].norm().item() == pytest.approx(2.0)
    assert limited[:2].tolist() == pytest.approx([1.2, 1.6])
    assert limited[3].item() == pytest.approx(1.0)


def test_velocity_command_limiter_keeps_commands_already_in_range():
    command = torch.tensor([[0.5, -0.4, 0.1, -0.3]])
    assert torch.allclose(limit_velocity_command(command, 2.0, 1.0), command)


def test_yaw_local_velocity_uses_forward_left_up_convention():
    velocity = torch.tensor([[1.0, 0.0, 0.2], [0.0, 1.0, -0.1]])
    yaw = torch.tensor([torch.pi / 2.0, torch.pi / 2.0])
    world = yaw_local_velocity_to_world(velocity, yaw)
    assert world[0].tolist() == pytest.approx([0.0, 1.0, 0.2], abs=1e-6)
    assert world[1].tolist() == pytest.approx([-1.0, 0.0, -0.1], abs=1e-6)


def test_vector_change_limiter_applies_acceleration_bound():
    previous = torch.tensor([0.0, 0.0, 0.0])
    desired = torch.tensor([3.0, 4.0, 0.0])
    limited = limit_vector_change(previous, desired, max_change=0.5)
    assert limited.tolist() == pytest.approx([0.3, 0.4, 0.0])


def test_braking_distance_limiter_reduces_only_outward_components():
    position = torch.tensor([0.9, -0.9, 0.0])
    velocity = torch.tensor([2.0, -2.0, 0.5])
    lower = torch.tensor([-1.0, -1.0, -1.0])
    upper = torch.tensor([1.0, 1.0, 1.0])
    limited = limit_velocity_for_braking_distance(
        position, velocity, lower, upper, braking_acceleration_mps2=2.0
    )
    assert limited.tolist() == pytest.approx(
        [0.6324555, -0.6324555, 0.5], abs=1e-6
    )


def test_shipped_probe_configuration_is_valid():
    config_path = Path(__file__).resolve().parents[2] / "configs" / "isaac_single.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    validate_probe_config(cfg)
    assert cfg["control"]["max_speed_mps"] == 2.0
    assert cfg["control"]["max_acceleration_mps2"] == 2.0
    assert cfg["control"]["control_hz"] == 20.0
    assert cfg["control"]["physics_steps_per_action"] == 6
    assert (
        cfg["sim"]["physics_dt"]
        * cfg["control"]["physics_steps_per_action"]
    ) == pytest.approx(1.0 / cfg["control"]["control_hz"])
    assert cfg["control"]["command_frame"] == "yaw_local"
    assert cfg["scene"]["size_m"] == [30.0, 30.0, 5.0]
    assert cfg["app"]["multi_gpu"] is False
    validate_d455m_config(cfg["camera"])
    assert cfg["camera"]["fixed_to_body"] is True
    assert cfg["camera"]["min_depth_m"] == 0.2
    assert cfg["camera"]["max_depth_m"] == 10.0
    assert cfg["camera"]["actor_resize"] == [64, 40]
    assert cfg["camera"]["probe"]["pose_sync_control_steps"] == 1
    assert cfg["acceptance"]["camera_pose_sync_yaw_abs_error_rad"] == 0.05
    assert cfg["navigation_backend"]["fixed_target_position_m"] == [2.5, 0.0, 1.5]
    assert cfg["navigation_backend"]["goal_position_tolerance_m"] == 0.5


def test_probe_scene_does_not_require_optional_orbit_extension():
    source_path = TRAINING_PACKAGE / "racer_rmappo" / "isaac_single_env.py"
    source = source_path.read_text(encoding="utf-8")
    assert "import omni.isaac.orbit" not in source


def test_d455m_inverse_depth_matches_smoke_contract_and_masks_invalid_values():
    depth = torch.tensor([[0.5, 0.9, 2.0, 20.0, 21.0, float("inf"), float("nan")]])
    inverse, valid = depth_to_normalized_inverse(depth, 0.9, 20.0)
    assert valid.tolist() == [[False, True, True, True, False, False, False]]
    assert inverse[0, 0].item() == 0.0
    assert inverse[0, 1].item() == pytest.approx(1.0)
    expected_two_m = ((1.0 / 2.0) - (1.0 / 20.0)) / (
        (1.0 / 0.9) - (1.0 / 20.0)
    )
    assert inverse[0, 2].item() == pytest.approx(expected_two_m)
    assert inverse[0, 3].item() == pytest.approx(0.0, abs=1e-7)
    assert torch.isfinite(inverse).all()


def test_d455m_actor_resize_preserves_thin_close_obstacle():
    inverse = torch.zeros(360, 640)
    inverse[123, 456] = 0.8
    resized = resize_inverse_depth_for_actor(inverse, 64, 40)
    assert resized.shape == (40, 64)
    assert resized.max().item() == pytest.approx(0.8)


def test_d455m_depth_summary_uses_center_patch_and_range_mask():
    depth = torch.full((9, 11), float("inf"))
    depth[3:6, 4:7] = 3.25
    summary = summarize_depth(depth, 0.9, 20.0, center_patch_px=3)
    assert summary["shape"] == [9, 11]
    assert summary["center_valid_fraction"] == pytest.approx(1.0)
    assert summary["center_median_m"] == pytest.approx(3.25)
    assert summary["valid_min_m"] == pytest.approx(3.25)
    assert summary["valid_max_m"] == pytest.approx(3.25)


@pytest.mark.parametrize("shape,size", [("sphere", [2.,2.,2.]),("cylinder", [.4,.4,4.])])
def test_round_scene_colliders_accept_explicit_diameters(shape,size):
    cfg=yaml.safe_load((Path(__file__).parents[2]/"configs/isaac_single.yaml").read_text())
    cfg["scene"]["obstacles"]=[dict(name="tree",shape=shape,size_m=size,position_m=[5.,5.,2.])]
    validate_probe_config(cfg)


@pytest.mark.parametrize("shape,size", [("sphere",[2.,2.,3.]),("cylinder",[1.,2.,3.]),("mesh",[1.,1.,1.])])
def test_round_scene_colliders_reject_ambiguous_geometry(shape,size):
    cfg=yaml.safe_load((Path(__file__).parents[2]/"configs/isaac_single.yaml").read_text())
    cfg["scene"]["obstacles"]=[dict(name="tree",shape=shape,size_m=size,position_m=[5.,5.,2.])]
    with pytest.raises(ValueError):
        validate_probe_config(cfg)


@pytest.mark.parametrize('distance,valid', [(.19,False),(.2,True),(5.1,True),(8.,True),(10.,True),(10.01,False),(float('inf'),False),(float('nan'),False)])
def test_active_depth_range_agrees_across_preprocessing_mapping_and_visibility(distance, valid):
    """Finite hits, RTX free-only MISS, and actor validity have distinct semantics."""
    import numpy as np
    from racer_rmappo.exploration_mapping import FrameStamp, MapSpec, ObservedVoxelMap, UNKNOWN, OCCUPIED
    from racer_rmappo.exploration_planning import frontier_in_camera_view
    cfg = yaml.safe_load((Path(__file__).parents[2]/'configs/isaac_single.yaml').read_text())
    camera = dict(cfg['camera'], width=1, height=1, cx=0., cy=0.)
    depth = torch.tensor([[distance]], dtype=torch.float64)
    inverse, mask = depth_to_normalized_inverse(depth, camera['min_depth_m'], camera['max_depth_m'])
    assert mask.item() == valid and torch.isfinite(inverse).all()
    spec = MapSpec((-1.,-1.,-1.), (28,4,4), .5)
    observed = ObservedVoxelMap(spec, 'depth-range')
    stats = observed.fuse(depth.numpy(), [0.,0.,0.], [1.,0.,0.,0.], camera,
                          FrameStamp('depth-range','drone_0',0,0.), stride=1)
    miss = bool(np.isposinf(distance) or (np.isfinite(distance) and distance > camera["max_depth_m"]))
    assert stats.valid_rays == int(valid or miss)
    if valid:
        endpoint = np.array(camera['mount_position_body_m']) + [distance,0.,0.]
        assert observed.snapshot().state[spec.index(endpoint)] == OCCUPIED
        assert frontier_in_camera_view([0.,0.,0.], 0., endpoint, camera)
    elif miss:
        assert stats.new_sensor_voxels > 0 and stats.occupied_updates == 0
        assert not np.any(observed.snapshot().state == OCCUPIED)
        assert observed.snapshot().state[spec.index([11., 0., 0.])] == UNKNOWN
    else:
        assert stats.new_sensor_voxels == 0
        assert np.all(observed.snapshot().state == UNKNOWN)
