from pathlib import Path
import copy

import pytest
import torch
import numpy as np

from racer_rmappo.batched_raycast_depth import combined_static_scene_mesh, pinhole_rays_body
from racer_rmappo.gpu_exploration_map import (
    GpuObservedSwarmMap,
    OCCUPIED,
    ResponsibilityScheduler,
    UNKNOWN,
)
from racer_rmappo.gpu_scene_clearance import GpuStaticSceneClearance
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.velocity_isaac_backend import scale_velocity_action
from racer_rmappo.independent_worlds import IndependentWorldEpisodes, PerWorldSensorHistory
from racer_rmappo.isaac_vector_swarm_probe import central_spawn_grid
from racer_rmappo.velocity_exploration_contract import (
    load_velocity_exploration_config,
    per_step_discount,
    resize_pinhole_intrinsics,
)
from racer_rmappo.velocity_exploration_model import (
    CentralizedTeamTransformerCritic,
    VelocityExplorationActor,
)
from racer_rmappo.velocity_exploration_reward import (
    ExplorationPotentialState,
    VelocityExplorationReward,
    exterior_clearance_from_centers,
    rvo_predicted_peer_clearance,
)
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer, should_stop_ppo_after_epoch


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "exploration_velocity_full.yaml"
THREE_AGENT_CONFIG = ROOT / "configs" / "exploration_velocity_three_agent.yaml"


def test_full_direct_config_uses_physical_time_discounts():
    cfg = load_velocity_exploration_config(CONFIG)
    assert cfg["training"]["curriculum_enabled"] is False
    assert cfg["scenario"]["agents_per_world"] == 16
    assert cfg["parallelism"]["initial_worlds"] == 12
    assert cfg["parallelism"]["reset_mode"] == "independent_world"
    assert cfg["timing"]["episode_steps"] == 1800
    assert cfg["ppo"]["num_steps"] == 128
    assert cfg["ppo"]["update_epochs"] == 4
    assert cfg["ppo"]["recurrent_sequence_length"] == 32
    assert cfg["ppo"]["num_minibatches"] == 16
    assert cfg["camera"]["sensor_native_resolution"] == [640, 360]
    assert cfg["camera"]["simulation_render_resolution"] == [320, 180]
    assert cfg["camera"]["training_backend"] == "warp_static_mesh"
    assert cfg["camera"]["evaluation_backend"] == "isaac_rtx"
    assert cfg["scenario"]["randomize_layout_each_reset"] is False
    assert cfg["ppo"]["gamma_per_step"] == pytest.approx(per_step_discount(0.99, 10.0))
    assert cfg["ppo"]["gae_lambda_per_step"] == pytest.approx(per_step_discount(0.95, 10.0))


def test_three_agent_config_preserves_transferable_network_and_balanced_batches():
    base = load_velocity_exploration_config(CONFIG)
    cfg = load_velocity_exploration_config(THREE_AGENT_CONFIG)
    assert cfg["scenario"]["agents_per_world"] == 3
    assert cfg["observation"]["max_neighbors"] == 2
    assert cfg["mapping"]["responsibility_layout"] == "radial_sectors"
    assert cfg["mapping"]["responsibility_regions"] == 3
    assert cfg["mapping"]["responsibility_coverage_mode"] == "horizontal_columns"
    assert cfg["parallelism"]["initial_worlds"] == 48
    assert cfg["ppo"]["num_steps"] == 256
    assert cfg["ppo"]["recurrent_sequence_length"] == 64
    assert cfg["ppo"]["update_epochs"] == 4
    assert cfg["ppo"]["num_minibatches"] == 24
    assert cfg["network"] == base["network"]
    assert 48 * (256 // 64) // 24 == 8  # world-sequences in every mini-batch


def test_ppo_kl_guard_uses_completed_epoch_average():
    assert not should_stop_ppo_after_epoch([], 0.015)
    # A single high-KL mini-batch should not stop the remaining epoch when the
    # completed epoch's average is still inside the configured trust region.
    assert not should_stop_ppo_after_epoch([0.001, 0.030, 0.001], 0.015)
    assert should_stop_ppo_after_epoch([0.020, 0.020], 0.015)


def test_rvo_reward_predictor_distinguishes_closing_from_separating_commands():
    positions = torch.tensor([[[0.0, 0.0, 1.5], [4.0, 0.0, 1.5]]])
    current_velocity = torch.zeros_like(positions)
    closing = rvo_predicted_peer_clearance(
        positions,
        current_velocity,
        torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]]),
        (0.4, 0.5, 0.25),
        horizon_s=5.0,
        command_delay_s=0.5,
    )
    separating = rvo_predicted_peer_clearance(
        positions,
        current_velocity,
        torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]]),
        (0.4, 0.5, 0.25),
        horizon_s=5.0,
        command_delay_s=0.5,
    )
    assert closing.min().item() < 0.0
    assert separating.min().item() > 3.0


def test_team_size_transfer_loads_networks_but_resets_ppo_state(tmp_path):
    source_cfg = copy.deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    target_cfg = copy.deepcopy(load_velocity_exploration_config(CONFIG))
    source_cfg["training"]["device"] = target_cfg["training"]["device"] = "cpu"
    source_cfg["training"]["output_dir"] = str(tmp_path / "source")
    target_cfg["training"]["output_dir"] = str(tmp_path / "target")
    source = VelocityMAPPOTrainer(source_cfg, object())
    with torch.no_grad():
        next(source.actor.parameters()).fill_(0.125)
    source.update_index, source.agent_transitions = 7, 12345
    checkpoint = source.save("three_agent.pt")
    target = VelocityMAPPOTrainer(target_cfg, object())
    target.initialize_weights(checkpoint)
    assert target.update_index == 0 and target.agent_transitions == 0
    assert target.initialized_from == str(checkpoint.resolve())
    assert torch.equal(next(source.actor.parameters()), next(target.actor.parameters()))


def test_resume_rejects_old_dynamics_but_explicit_weight_transfer_works(tmp_path):
    from types import SimpleNamespace
    from racer_rmappo.flight_model import flight_model_contract
    import yaml

    cfg = copy.deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg["training"]["device"] = "cpu"
    cfg["training"]["output_dir"] = str(tmp_path)
    trainer = VelocityMAPPOTrainer(cfg, object())
    old = trainer.save("old_dynamics.pt")
    isaac = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/isaac_single.yaml").read_text())
    trainer.backend = SimpleNamespace(flight_model_contract=flight_model_contract(isaac))
    with pytest.raises(ValueError, match="flight model differs"):
        trainer.load(old)
    trainer.initialize_weights(old)
    assert trainer.update_index == 0
    trainer.update_index = 3
    current = trainer.save("su17.pt")
    trainer.update_index = 0
    trainer.load(current)
    assert trainer.update_index == 3


def test_velocity_action_envelope_matches_fixed_forward_camera():
    cfg = load_velocity_exploration_config(CONFIG)
    action = torch.tensor([
        [1.0, 0.0, 1.0, 1.0],
        [-1.0, 0.0, -1.0, -1.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ])
    scaled = scale_velocity_action(action, cfg["vehicle"])
    assert scaled[0].tolist() == pytest.approx([2.0, 0.0, 0.5, 1.0])
    assert scaled[1].tolist() == pytest.approx([-0.3, 0.0, -0.5, -1.0])
    assert scaled[2, 1].item() == pytest.approx(0.5)
    assert torch.linalg.vector_norm(scaled[:, :2], dim=-1).max().item() <= 2.0 + 1.0e-6


def test_central_spawn_grid_fits_launch_zone_and_surface_clearance():
    spawn = torch.as_tensor(central_spawn_grid(16, spacing_m=2.0, altitude_m=1.5))
    assert spawn.shape == (16, 3)
    assert torch.max(spawn[:, :2].abs()) == pytest.approx(3.0)
    distance = torch.cdist(spawn, spawn)
    distance.fill_diagonal_(float("inf"))
    exterior_gap = distance.min() - (0.4**2 + 0.5**2) ** 0.5
    assert exterior_gap >= 1.0


def test_camera_resize_preserves_pixel_center_fov():
    camera = {"width": 640, "height": 360, "fx": 577.296, "fy": 577.296,
              "cx": 319.5, "cy": 179.5}
    camera = resize_pinhole_intrinsics(camera, 320, 180)
    assert camera == pytest.approx({"width": 320, "height": 180, "fx": 288.648,
                                    "fy": 288.648, "cx": 159.5, "cy": 89.5})


def test_batched_raycast_pinhole_uses_body_camera_axes_and_pixel_centers():
    camera = {
        "width": 3, "height": 3, "fx": 2.0, "fy": 2.0, "cx": 1.0, "cy": 1.0,
        "forward_axis_body": [1.0, 0.0, 0.0], "up_axis_body": [0.0, 0.0, 1.0],
    }
    rays = pinhole_rays_body(camera, device="cpu").reshape(3, 3, 3)
    assert torch.allclose(rays[1, 1], torch.tensor([1.0, 0.0, 0.0]))
    assert rays[1, 2, 1] < 0.0  # image right is body right (-Y)
    assert rays[0, 1, 2] > 0.0  # image top is body up (+Z)
    assert torch.allclose(torch.linalg.vector_norm(rays, dim=-1), torch.ones(3, 3))


def test_combined_raycast_mesh_keeps_worlds_separate_and_matches_box_extent():
    layouts = [
        [{"shape": "box", "position_m": [2.0, 0.0, 1.0], "size_m": [2.0, 4.0, 2.0]}],
        [{"shape": "cylinder", "position_m": [0.0, 0.0, 1.5], "size_m": [2.0, 2.0, 3.0]}],
    ]
    vertices, faces = combined_static_scene_mesh([150.0, 150.0], layouts, [[0, 0, 0], [180, 0, 0]])
    assert vertices.dtype == np.float32 and faces.dtype == np.int32
    assert faces.shape[1] == 3
    # Two 150 m grounds are present and the second world's geometry is translated.
    assert vertices[:, 0].min() == pytest.approx(-75.0)
    assert vertices[:, 0].max() == pytest.approx(255.0)
    assert np.any(np.isclose(vertices[:, 0], 180.0 + 1.0, atol=1.0e-5))


def _tiny_camera():
    return {
        "width": 3, "height": 3, "fx": 2.0, "fy": 2.0, "cx": 1.0, "cy": 1.0,
        "forward_axis_body": [1.0, 0.0, 0.0], "up_axis_body": [0.0, 0.0, 1.0],
        "mount_position_body_m": [0.0, 0.0, 0.0], "min_depth_m": 0.2,
        "max_depth_m": 2.0,
    }


def test_gpu_map_fuses_miss_as_free_and_resets_only_selected_world():
    mapper = GpuObservedSwarmMap(
        2, 2, _tiny_camera(), size_m=(4.0, 4.0, 2.0), resolution_m=0.5,
        pixel_stride=1, device="cpu",
    )
    depth = torch.full((2, 2, 3, 3), float("inf"))
    positions = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.5, 1.0]]] * 2)
    quaternion = torch.zeros(2, 2, 4)
    quaternion[..., 0] = 1.0
    result = mapper.fuse(depth, positions, quaternion)
    assert (result["team_unique_new_voxels"] > 0).all()
    assert (mapper.state != UNKNOWN).any()
    preserved = mapper.state[1].clone()
    mapper.reset_indices([0])
    assert torch.all(mapper.state[0] == UNKNOWN)
    assert torch.equal(mapper.state[1], preserved)


def test_local_map_features_and_scheduler_have_independent_world_state():
    mapper = GpuObservedSwarmMap(
        2, 16, _tiny_camera(), size_m=(4.0, 4.0, 2.0), resolution_m=0.5,
        device="cpu",
    )
    positions = torch.zeros(2, 16, 3)
    positions[..., 2] = 1.0
    scheduler = ResponsibilityScheduler(2, device="cpu")
    coverage = torch.zeros(2, 16)
    coverage[0, 0] = 1.0
    active = scheduler.update(coverage, positions)
    assert active[0, 0] != 0 and active[1, 0] == 0
    features = mapper.local_features(positions, torch.zeros(2, 16), active, shape_zyx=(4, 6, 6))
    assert features.shape == (2, 16, 5, 4, 6, 6)
    scheduler.reset_indices([0])
    assert torch.equal(scheduler.active_region[0], scheduler.home_region[0])


def test_three_radial_regions_and_observation_tokens_scale_with_team_size():
    mapper = GpuObservedSwarmMap(
        1,
        3,
        _tiny_camera(),
        size_m=(6.0, 6.0, 2.0),
        resolution_m=0.5,
        responsibility_layout="radial_sectors",
        responsibility_grid=(1, 3),
        responsibility_regions=3,
        responsibility_reference_radius_m=1.5,
        responsibility_coverage_mode="horizontal_columns",
        device="cpu",
    )
    assert mapper.region_coverage().shape == (1, 3)
    assert torch.equal(torch.unique(mapper.region_ids), torch.tensor([0, 1, 2], dtype=torch.int16))
    mapper.state[:, 0] = 0
    assert torch.allclose(mapper.region_coverage(), torch.ones(1, 3))
    mapper.state.fill_(UNKNOWN)
    scheduler = ResponsibilityScheduler(
        1, agents=3, region_centers_xy=mapper.region_centers_xy, device="cpu"
    )
    builder = VelocityObservationBuilder(
        mapper, scheduler, communication_radius_m=30.0, local_shape_zyx=(4, 6, 6), episode_steps=20
    )
    state = torch.zeros(1, 3, 13)
    state[..., 3] = 1.0
    state[..., 2] = 1.0
    state[0, :, :2] = mapper.region_centers_xy * 0.1
    observation, critic, potential, metrics = builder.build(
        state, torch.ones(1, 3, 4, 40, 64), torch.zeros(1, 3, 4), torch.tensor([3])
    )
    assert observation["neighbors"].shape == (1, 3, 2, 11)
    assert observation["neighbor_valid"].shape == (1, 3, 2)
    assert critic["agent_state"].shape == (1, 3, 32)
    assert potential.region_distance_m.shape == metrics["home_coverage"].shape == (1, 3)


def test_local_map_exposes_inflated_known_obstacle_without_blocking_all_unknown():
    mapper = GpuObservedSwarmMap(
        1, 16, _tiny_camera(), size_m=(4.0, 4.0, 2.0), resolution_m=0.5,
        device="cpu",
    )
    positions = torch.zeros(1, 16, 3)
    positions[..., 2] = 1.0
    center_xyz = torch.floor((positions[0, 0] - mapper.origin_xyz) / mapper.resolution).long()
    mapper.state[0, center_xyz[2], center_xyz[1], center_xyz[0]] = OCCUPIED
    active = torch.zeros(1, 16, dtype=torch.long)
    raw = mapper.local_features(
        positions, torch.zeros(1, 16), active, shape_zyx=(3, 5, 5), obstacle_inflation_m=0.0
    )
    inflated = mapper.local_features(
        positions, torch.zeros(1, 16), active, shape_zyx=(3, 5, 5), obstacle_inflation_m=0.5
    )
    assert inflated[0, 0, 2].sum() > raw[0, 0, 2].sum()
    # Inflation annotates proximity to a known obstacle; it does not erase the
    # separate unknown-space signal needed for exploration.
    assert torch.any((inflated[0, 0, 0] == 1.0) & (inflated[0, 0, 2] == 1.0))
    assert torch.any((inflated[0, 0, 0] == 1.0) & (inflated[0, 0, 2] == 0.0))


def test_velocity_observation_contract_shapes_for_sixteen_agent_world():
    mapper = GpuObservedSwarmMap(
        1, 16, _tiny_camera(), size_m=(4.0, 4.0, 2.0), resolution_m=0.5, device="cpu"
    )
    scheduler = ResponsibilityScheduler(1, device="cpu")
    builder = VelocityObservationBuilder(
        mapper, scheduler, communication_radius_m=30.0, local_shape_zyx=(4, 6, 6), episode_steps=20
    )
    state = torch.zeros(1, 16, 13)
    state[..., 3] = 1.0
    state[..., 2] = 1.0
    state[0, :, 0] = torch.linspace(-1.5, 1.5, 16)
    observation, critic, potential, metrics = builder.build(
        state, torch.ones(1, 16, 4, 40, 64), torch.zeros(1, 16, 4), torch.tensor([3])
    )
    assert observation["ego"].shape == (1, 16, 15)
    assert observation["task"].shape == (1, 16, 12)
    assert observation["neighbors"].shape == (1, 16, 15, 11)
    assert observation["neighbor_valid"].shape == (1, 16, 15)
    assert critic["agent_state"].shape == (1, 16, 32)
    assert critic["global_map"].shape == (1, 4, 8, 16, 16)
    assert potential.region_distance_m.shape == metrics["home_coverage"].shape == (1, 16)


def test_gpu_scene_clearance_is_world_batched_and_surface_referenced():
    layouts = [[{"shape": "box", "position_m": [2.0, 0.0, 1.0], "size_m": [1.0, 2.0, 2.0]}],
               [{"shape": "cylinder", "position_m": [0.0, 2.0, 1.0], "size_m": [1.0, 1.0, 2.0]}]]
    clearance = GpuStaticSceneClearance(layouts, (0.4, 0.5, 0.25), device="cpu")
    positions = torch.tensor([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]])
    gap = clearance.surface_gap(positions)
    radius = 0.5 * (0.4**2 + 0.5**2 + 0.25**2) ** 0.5
    assert gap.shape == (2, 1)
    assert gap[0, 0].item() == pytest.approx(1.5 - radius)
    assert gap[1, 0].item() == pytest.approx(1.5 - radius)
    predicted = clearance.predictive_surface_gap(
        positions, torch.tensor([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]),
        horizon_s=1.0, samples=2,
    )
    assert torch.all(predicted < gap)


def _observations(worlds=2, agents=16):
    return {
        "depth": torch.rand(worlds, agents, 4, 40, 64),
        "local_map": torch.rand(worlds, agents, 5, 8, 32, 32),
        "ego": torch.rand(worlds, agents, 15),
        "task": torch.rand(worlds, agents, 12),
        "neighbors": torch.rand(worlds, agents, 15, 11),
        "neighbor_valid": torch.rand(worlds, agents, 15) > 0.2,
    }


def test_velocity_actor_shapes_and_empty_neighbor_rows_are_finite():
    actor = VelocityExplorationActor()
    observation = _observations(worlds=2, agents=3)
    observation["neighbor_valid"][0, 0] = False
    hidden = actor.initial_hidden(2, 3, "cpu")
    action, log_prob, entropy, next_hidden = actor.step(observation, hidden)
    assert action.shape == (2, 3, 4)
    assert log_prob.shape == entropy.shape == (2, 3)
    assert next_hidden.shape == (2, 3, 256)
    assert torch.isfinite(action).all()
    assert torch.isfinite(next_hidden).all()
    assert (action.abs() <= 1.0).all()


def test_neighbor_attention_is_permutation_invariant():
    torch.manual_seed(4)
    actor = VelocityExplorationActor().eval()
    observation = _observations(worlds=1, agents=2)
    hidden = actor.initial_hidden(1, 2, "cpu")
    with torch.no_grad():
        original = actor.step(observation, hidden, deterministic=True)[0]
        permutation = torch.randperm(15)
        permuted = dict(observation)
        permuted["neighbors"] = observation["neighbors"][:, :, permutation]
        permuted["neighbor_valid"] = observation["neighbor_valid"][:, :, permutation]
        changed = actor.step(permuted, hidden, deterministic=True)[0]
    assert torch.allclose(original, changed, atol=1e-5, rtol=1e-5)


def test_centralized_critic_is_equivariant_to_agent_permutation():
    torch.manual_seed(5)
    critic = CentralizedTeamTransformerCritic().eval()
    state = torch.randn(2, 4, 32)
    global_map = torch.randn(2, 4, 8, 16, 16)
    permutation = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        values = critic(state, global_map)
        permuted = critic(state[:, permutation], global_map)
    assert torch.allclose(permuted, values[:, permutation], atol=1e-5, rtol=1e-5)


class _SelectiveComponent:
    def __init__(self, values):
        self.values = torch.tensor(values, dtype=torch.long)

    def reset_indices(self, ids):
        self.values[ids] = 0


def test_independent_reset_preserves_other_worlds_and_clears_only_its_memory():
    episodes = IndependentWorldEpisodes(3, 16, episode_steps=5)
    episodes.steps[:] = torch.tensor([2, 4, 3])
    component = _SelectiveComponent([7, 8, 9])
    hidden = torch.ones(3, 16, 6)
    ids, starts = episodes.reset_done(
        torch.tensor([False, True, False]),
        torch.tensor([False, False, False]),
        [component],
    )
    assert ids == [1]
    assert episodes.steps.tolist() == [2, 0, 3]
    assert episodes.episode_ids.tolist() == [0, 1, 0]
    assert component.values.tolist() == [7, 0, 9]
    cleared = episodes.clear_recurrent_state(hidden, starts)
    assert torch.equal(cleared[0], hidden[0])
    assert torch.count_nonzero(cleared[1]) == 0
    assert torch.equal(cleared[2], hidden[2])


def test_sensor_history_partial_reset_does_not_clear_peer_worlds():
    history = PerWorldSensorHistory(3, 2, 4, 3, 5, device="cpu")
    history.depth[:] = 1.0
    history.ready[:] = True
    history.reset_indices([1])
    assert torch.count_nonzero(history.depth[1]) == 0
    assert torch.all(history.depth[0] == 1.0) and torch.all(history.depth[2] == 1.0)
    assert history.ready.tolist() == [True, False, True]
    assert history.map_epoch.tolist() == [0, 1, 0]


def test_potential_reward_uses_surface_gap_and_terminal_successor_zero():
    cfg = load_velocity_exploration_config(CONFIG)
    reward = VelocityExplorationReward(cfg["reward"], cfg["ppo"]["gamma_per_second"])
    assert cfg["reward"]["total_scale"] == pytest.approx(0.25)
    shape = (1, 2)
    before = ExplorationPotentialState(
        region_distance_m=torch.full(shape, 10.0),
        assigned_coverage=torch.full(shape, 0.10),
        visible_unknown_fraction=torch.full(shape, 0.20),
        reference_yaw_error_rad=torch.full(shape, 0.50),
    )
    after = ExplorationPotentialState(
        region_distance_m=torch.full(shape, 8.0),
        assigned_coverage=torch.full(shape, 0.12),
        visible_unknown_fraction=torch.full(shape, 0.25),
        reference_yaw_error_rad=torch.full(shape, 0.25),
    )
    total, components = reward.transition(
        assigned_new_voxels=torch.ones(shape),
        team_unique_new_voxels=torch.ones(shape),
        obstacle_clearance_m=torch.full(shape, 2.0),
        nearest_peer_center_distance_m=torch.full(shape, 2.0),
        action=torch.zeros(1, 2, 4),
        previous_action=torch.zeros(1, 2, 4),
        potential_before=before,
        potential_after=after,
        elapsed_seconds=0.1,
        collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool),
        terminated=torch.zeros(shape, dtype=torch.bool),
    )
    assert total.shape == shape
    assert components["rule_potential"].min() > 0.0
    assert torch.allclose(components["blind_motion"], torch.zeros_like(total))
    assert "predictive_peer" in components
    assert "predictive_obstacle" in components
    # 0.4 x 0.5 m horizontal envelope has radius sqrt(.4^2+.5^2)/2.
    gap = exterior_clearance_from_centers(torch.tensor([2.0]), (0.4, 0.5, 0.25))
    assert gap.item() == pytest.approx(2.0 - (0.4**2 + 0.5**2) ** 0.5)


def test_reward_penalizes_motion_outside_fixed_camera_view():
    cfg = load_velocity_exploration_config(CONFIG)
    reward = VelocityExplorationReward(cfg["reward"], cfg["ppo"]["gamma_per_second"])
    shape = (1, 3)
    potential = ExplorationPotentialState(
        region_distance_m=torch.ones(shape), assigned_coverage=torch.zeros(shape),
        visible_unknown_fraction=torch.zeros(shape), reference_yaw_error_rad=torch.zeros(shape),
    )
    action = torch.tensor([[[0.8, 0.1, 0.0, 0.0], [-0.8, 0.0, 0.0, 0.0], [0.0, 0.8, 0.0, 0.0]]])
    _, components = reward.transition(
        assigned_new_voxels=torch.zeros(shape), team_unique_new_voxels=torch.zeros(shape),
        obstacle_clearance_m=torch.full(shape, 2.0), nearest_peer_center_distance_m=torch.full(shape, 3.0),
        action=action, previous_action=action, potential_before=potential, potential_after=potential,
        elapsed_seconds=0.1, collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool), terminated=torch.zeros(shape, dtype=torch.bool),
    )
    assert components["blind_motion"][0, 0] == 0.0
    assert components["blind_motion"][0, 1] < 0.0
    assert components["blind_motion"][0, 2] < 0.0


def test_reference_yaw_style_guides_turn_rate_without_overriding_policy_action():
    cfg = load_velocity_exploration_config(CONFIG)
    reward_cfg = dict(cfg["reward"])
    reward_cfg["max_yaw_rate_rps"] = cfg["vehicle"]["max_yaw_rate_rps"]
    reward = VelocityExplorationReward(reward_cfg, cfg["ppo"]["gamma_per_second"])
    shape = (1, 3)
    before = ExplorationPotentialState(
        region_distance_m=torch.ones(shape),
        assigned_coverage=torch.zeros(shape),
        visible_unknown_fraction=torch.zeros(shape),
        reference_yaw_error_rad=torch.tensor([[0.5, -2.0, 0.0]]),
    )
    action = torch.tensor([[[0.0, 0.0, 0.0, 0.5],
                            [0.0, 0.0, 0.0, -1.0],
                            [0.0, 0.0, 0.0, 0.0]]])
    _, components = reward.transition(
        assigned_new_voxels=torch.zeros(shape),
        team_unique_new_voxels=torch.zeros(shape),
        obstacle_clearance_m=torch.full(shape, 2.0),
        nearest_peer_center_distance_m=torch.full(shape, 3.0),
        action=action,
        previous_action=action,
        potential_before=before,
        potential_after=before,
        elapsed_seconds=0.1,
        collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool),
        terminated=torch.zeros(shape, dtype=torch.bool),
    )
    # 0.5 rad error requests +0.5 normalized yaw, while large errors saturate
    # at one. Matching remains a reward preference, not an action replacement.
    assert torch.allclose(components["reference_yaw_style"], torch.zeros(shape))

    mismatched = action.clone()
    mismatched[..., 3] = 0.0
    _, mismatch_components = reward.transition(
        assigned_new_voxels=torch.zeros(shape),
        team_unique_new_voxels=torch.zeros(shape),
        obstacle_clearance_m=torch.full(shape, 2.0),
        nearest_peer_center_distance_m=torch.full(shape, 3.0),
        action=mismatched,
        previous_action=mismatched,
        potential_before=before,
        potential_after=before,
        elapsed_seconds=0.1,
        collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool),
        terminated=torch.zeros(shape, dtype=torch.bool),
    )
    assert mismatch_components["reference_yaw_style"][0, 0] < 0.0
    assert mismatch_components["reference_yaw_style"][0, 1] < 0.0
    assert mismatch_components["reference_yaw_style"][0, 2] == 0.0


def test_reference_forward_style_activates_only_after_camera_alignment():
    cfg = load_velocity_exploration_config(CONFIG)
    reward = VelocityExplorationReward(cfg["reward"], cfg["ppo"]["gamma_per_second"])
    shape = (1, 3)
    before = ExplorationPotentialState(
        region_distance_m=torch.tensor([[10.0, 10.0, 0.5]]),
        assigned_coverage=torch.zeros(shape),
        visible_unknown_fraction=torch.zeros(shape),
        reference_yaw_error_rad=torch.tensor([[0.0, torch.pi, 0.0]]),
    )
    # Aligned and distant requests 0.75 forward; facing away requests zero;
    # a sub-metre reference smoothly reduces the target to 0.375.
    matching = torch.tensor([[[0.75, 0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, -1.0],
                              [0.375, 0.0, 0.0, 0.0]]])
    _, components = reward.transition(
        assigned_new_voxels=torch.zeros(shape),
        team_unique_new_voxels=torch.zeros(shape),
        obstacle_clearance_m=torch.full(shape, 2.0),
        nearest_peer_center_distance_m=torch.full(shape, 3.0),
        action=matching,
        previous_action=matching,
        potential_before=before,
        potential_after=before,
        elapsed_seconds=0.1,
        collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool),
        terminated=torch.zeros(shape, dtype=torch.bool),
    )
    assert torch.allclose(components["reference_forward_style"], torch.zeros(shape))

    stopped = matching.clone()
    stopped[..., 0] = 0.0
    _, stopped_components = reward.transition(
        assigned_new_voxels=torch.zeros(shape),
        team_unique_new_voxels=torch.zeros(shape),
        obstacle_clearance_m=torch.full(shape, 2.0),
        nearest_peer_center_distance_m=torch.full(shape, 3.0),
        action=stopped,
        previous_action=stopped,
        potential_before=before,
        potential_after=before,
        elapsed_seconds=0.1,
        collision=torch.zeros(shape, dtype=torch.bool),
        out_of_bounds=torch.zeros(shape, dtype=torch.bool),
        terminated=torch.zeros(shape, dtype=torch.bool),
    )
    assert stopped_components["reference_forward_style"][0, 0] < 0.0
    assert stopped_components["reference_forward_style"][0, 1] == 0.0
    assert stopped_components["reference_forward_style"][0, 2] < 0.0

