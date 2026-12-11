import copy

import numpy as np
import pytest
import torch

from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, ResponsibilityScheduler
from racer_rmappo.independent_worlds import IndependentWorldEpisodes
from racer_rmappo.velocity_coverage_diagnostics import (
    VelocityCoverageDiagnostics, compare_duration_reports, evaluation_episode_steps,
    horizontal_region_coverage, validate_evaluation_flight_model,
)
from racer_rmappo.velocity_observation import VelocityObservationBuilder


def make_mapper():
    camera = {"width": 1, "height": 1, "fx": 2., "fy": 2., "cx": 0., "cy": 0.,
              "forward_axis_body": [1., 0., 0.], "up_axis_body": [0., 0., 1.],
              "mount_position_body_m": [0., 0., 0.], "min_depth_m": .2, "max_depth_m": 1.}
    return GpuObservedSwarmMap(
        2, 2, camera, size_m=(4., 4., 2.), pixel_stride=1,
        responsibility_grid=(1, 2), responsibility_regions=2,
        responsibility_coverage_mode="horizontal_columns", device="cpu",
    )


def test_optional_full_fused_states_survive_world_reset_without_truth_reference(tmp_path):
    from test_velocity_training_diagnostics import info

    mapper = make_mapper()
    mapper.state[1, 0, 0, 0] = 0
    mapper.state[1, 0, 0, 1] = 1
    expected = mapper.state[1].clone().numpy()
    tracker = VelocityCoverageDiagnostics(2, 2, 10, save_observed_state=True)
    tracker(mapper, info())  # world 1 terminates here; snapshot must precede reset
    mapper.reset_indices([1])
    report = tracker.report(tmp_path / 'full_maps.npz')
    with np.load(tmp_path / 'full_maps.npz') as saved:
        actual = saved['step000001_world001_observed_state_3d']
        assert actual.dtype == np.int8
        np.testing.assert_array_equal(actual, expected)
        assert set(np.unique(actual)) == {-1, 0, 1}
        assert not any('explorable_free' in key for key in saved.files)
    assert report['full_observed_state_saved']


def test_area_novelty_does_not_reward_another_height_or_reclassification_twice():
    mapper = make_mapper()
    positions = torch.zeros(2, 2, 3)
    positions[..., 2] = .5
    quaternions = torch.zeros(2, 2, 4)
    quaternions[..., 0] = 1.
    depth = torch.full((2, 2, 1, 1), float("inf"))
    first = mapper.fuse(depth, positions, quaternions)
    assert (first["team_unique_new_columns"] > 0).all()
    positions[..., 2] = 1.5
    other_height = mapper.fuse(depth, positions, quaternions)
    assert (other_height["team_unique_new_voxels"] > 0).all()
    assert not other_height["team_unique_new_columns"].any()
    mapper.state.fill_(-1)
    mapper.score.zero_()
    reclassified = mapper.fuse(depth, positions, quaternions)
    assert (reclassified["team_unique_new_voxels"] > 0).all()
    assert not reclassified["team_unique_new_columns"].any()
    preserved = mapper.seen_columns[1].clone()
    mapper.reset_indices([0])
    assert not mapper.seen_columns[0].any()
    assert torch.equal(mapper.seen_columns[1], preserved)
    new_episode = mapper.fuse(depth, positions, quaternions, world_mask=torch.tensor([True, False]))
    assert new_episode["team_unique_new_columns"][0] > 0
    assert new_episode["team_unique_new_columns"][1] == 0


def test_whole_map_coverage_uses_area_weights_for_unequal_regions():
    ids = torch.tensor([[0, 1, 1, 1]])
    columns = torch.tensor([[[True, False, False, False]]])
    regional, whole = horizontal_region_coverage(columns, ids, 2)
    assert regional.tolist() == [[1., 0.]]
    assert whole.item() == .25  # mean of region fractions would incorrectly give .5


def test_extending_timeout_preserves_policy_clock_and_bounds_after_training_deadline():
    mapper = make_mapper()
    scheduler = ResponsibilityScheduler(2, 2, region_centers_xy=mapper.region_centers_xy, device="cpu")
    builder = VelocityObservationBuilder(mapper, scheduler, episode_steps=2400, local_shape_zyx=(4, 6, 6))
    state = torch.zeros(2, 2, 13)
    state[..., 3] = 1.
    state[..., 2] = 1.
    depth = torch.ones(2, 2, 4, 4, 4)
    action = torch.zeros(2, 2, 4)
    for steps, expected in [(1200, .5), (2400, 1.), (4800, 1.)]:
        observation, *_ = builder.build(state, depth, action, torch.full((2,), steps))
        assert torch.all(observation["ego"][..., -1] == expected)
    episodes = IndependentWorldEpisodes(2, 2, evaluation_episode_steps(10, 2400, 480))
    episodes.steps.fill_(2399)
    _, truncated = episodes.advance()
    assert not truncated.any()
    assert builder.episode_steps == 2400
    with pytest.raises(ValueError):
        evaluation_episode_steps(10, 2400, .15)


def test_terminal_maps_and_coverage_are_saved_before_reset_and_minimum_is_not_mean(tmp_path):
    mapper = make_mapper()
    mapper.state[0] = 0
    mapper.seen_columns[0] = True
    coverage = mapper.region_coverage()
    info = {
        "home_coverage": coverage, "episode_ids": torch.zeros(2, dtype=torch.long),
        "episode_steps": torch.ones(2, dtype=torch.long),
        "team_unique_new_columns": torch.tensor([2., 0.]),
        "team_unique_new_voxels": torch.tensor([3., 0.]),
        "rvo_predicted_peer_clearance_m": torch.tensor([[.8, 1.], [2., 3.]]),
        "terminated": torch.tensor([True, False]), "truncated": torch.tensor([False, False]),
        "collision": torch.tensor([[True, False], [False, False]]),
        "out_of_bounds": torch.zeros(2, 2, dtype=torch.bool),
        "team_completed": torch.zeros(2, dtype=torch.bool),
        "active_region": torch.tensor([[0, 1], [0, 1]]),
        "supporting": torch.zeros(2, 2, dtype=torch.bool),
    }
    tracker = VelocityCoverageDiagnostics(2, 2, 1, snapshot_steps=[2])
    tracker(mapper, info)
    mapper.reset_indices([0])
    info.update(home_coverage=mapper.region_coverage(), episode_ids=torch.tensor([1, 0]),
                terminated=torch.zeros(2, dtype=torch.bool), collision=torch.zeros(2, 2, dtype=torch.bool),
                rvo_predicted_peer_clearance_m=torch.full((2, 2), 2.),
                team_unique_new_columns=torch.zeros(2), team_unique_new_voxels=torch.zeros(2))
    tracker(mapper, info)
    result = tracker.report(tmp_path / "maps.npz")
    assert result["episode_ends"][0]["final_home_coverage"] == [1., 1.]
    assert result["episode_ends"][0]["final_whole_map_coverage"] == 1.
    assert result["final_measurement"]["whole_map_coverage"] == [0., 0.]
    assert result["minimum_rvo_peer_clearance_m"] == pytest.approx(.8)
    assert result["time_mean_minimum_rvo_peer_clearance_m"] == pytest.approx(1.4)
    maps = np.load(tmp_path / "maps.npz")
    assert maps["step000001_world000_known"].all()
    assert not maps["step000002_world000_known"].any()


def test_evaluation_rejects_silent_dynamics_change_and_requires_explicit_legacy_mode():
    old = {"model": "Hummingbird", "controller": {"version": "lee_position_v1"}, "source_commit": None}
    current = {"model": "su17", "controller": {"version": "velocity_pid_v2"}, "source_commit": "example"}
    assert validate_evaluation_flight_model({"flight_model_contract": current}, current)
    with pytest.raises(ValueError, match="flight model differs"):
        validate_evaluation_flight_model({"flight_model_contract": old}, current)
    with pytest.raises(ValueError, match="legacy checkpoint"):
        validate_evaluation_flight_model({}, current, legacy_hummingbird=True)
    with pytest.raises(ValueError, match="legacy checkpoint"):
        validate_evaluation_flight_model({}, old)
    assert validate_evaluation_flight_model({}, old, legacy_hummingbird=True)


def reports_for_prefix_test():
    def sample(step, coverage):
        return {"step": step, "region_coverage": [[coverage, coverage], [coverage, coverage]],
                "whole_map_coverage": [coverage, coverage], "new_columns_since_previous_sample": [1, 1]}
    base = {"passed": True, "deterministic": True, "checkpoint": "frozen.pt", "checkpoint_update": 146,
            "seed": 0, "layout_seed": 7, "worlds": 2, "agents_per_world": 2,
            "flight_model_contract": {}, "policy_clock_training_steps": 2}
    short, long = copy.deepcopy(base), copy.deepcopy(base)
    trajectory = [{"step": s, "positions": [[[0., 0., 1.]] * 2] * 2,
                   "actions": [[[0.] * 4] * 2] * 2} for s in [0, 1]]
    short.update(steps=2, trajectory_samples=copy.deepcopy(trajectory), coverage_diagnostics={
        "samples": [sample(1, .1), sample(2, .2)], "episode_ends": []})
    long.update(steps=4, trajectory_samples=copy.deepcopy(trajectory), coverage_diagnostics={
        "samples": [sample(1, .1), sample(2, .2), sample(3, .25), sample(4, .3)],
        "episode_ends": [{"world": 0, "global_step": 3, "reason": "collision"},
                         {"world": 1, "global_step": 4, "reason": "timeout"}]})
    return short, long


def test_duration_comparison_requires_common_prefix_and_excludes_reset_worlds():
    short, long = reports_for_prefix_test()
    result = compare_duration_reports(short, long)
    assert result["prefix_passed"]
    assert result["continuous_first_episode_worlds"] == [1]
    assert result["continuous_world_coverage_gain_mean"] == pytest.approx(.1)
    long["coverage_diagnostics"]["samples"][1]["region_coverage"][0][0] += .01
    assert not compare_duration_reports(short, long)["prefix_passed"]


def test_duration_comparison_rejects_different_weights_or_layouts():
    short, long = reports_for_prefix_test()
    long["layout_seed"] = 8
    with pytest.raises(ValueError, match="layout_seed differs"):
        compare_duration_reports(short, long)
