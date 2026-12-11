"""Reward invariants for optional fixed-goal yaw shaping."""
import math
from pathlib import Path
import sys
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer_rmappo.reward import NearGoalYawReward
from racer_rmappo.config import load_config, validate_config


def scalar(x):
    return torch.tensor([[x]], dtype=torch.float64)


def reward(old_d, old_y, new_d, new_y, terminal=False, gamma=.99):
    shaping = NearGoalYawReward({"weight": 2.}, gamma)
    return shaping(scalar(old_d), scalar(old_y), scalar(new_d), scalar(new_y),
                   torch.tensor([[terminal]])).item()


def test_disabled_reward_and_far_or_aligned_states_are_zero():
    off = NearGoalYawReward({}, .99)
    assert off(scalar(.2), scalar(1.), scalar(.2), scalar(0.), torch.tensor([[False]])).item() == 0
    assert reward(2., 1.2, 2., .1) == 0
    assert reward(1.2, 0., .4, 0.) == 0


def test_alignment_improves_reward_near_goal_and_angles_are_periodic():
    assert reward(.4, 1., .4, .8) > 0
    assert reward(.4, .8, .4, 1.) < 0
    assert reward(.4, 1., .4, .8) == pytest.approx(reward(.4, 1.+2*math.pi, .4, .8-2*math.pi))
    assert reward(.4, 1., .4, .8) == pytest.approx(reward(.4, -1., .4, -.8))
    assert 0 < reward(1., 1., 1., .8) < reward(.4, 1., .4, .8)


def test_discounted_closed_path_cannot_accumulate_shaping_reward():
    path = [(2., 0.), (.9, 1.), (.4, .3), (.4, 1.4), (1.2, .8), (2., 0.)]
    total = sum(.99**i * reward(*a, *b, terminal=i==len(path)-2)
                for i,(a,b) in enumerate(zip(path[:-1], path[1:])))
    assert total == pytest.approx(0., abs=1e-12)


def test_terminal_potential_is_zero_even_when_physical_pose_is_misaligned():
    shaping = NearGoalYawReward({"weight":2.}, .99)
    expected = -shaping.potential(scalar(.4),scalar(1.)).item()
    assert reward(.4,1.,.3,.8,terminal=True) == pytest.approx(expected)
    assert reward(.4,1.,3.,0.,terminal=True) == pytest.approx(expected)


@pytest.mark.parametrize("change", [{"weight":-1.}, {"weight":float("nan")},
    {"start_distance_m":.5,"full_distance_m":.5}, {"full_distance_m":-1.}])
def test_invalid_shaping_configuration_is_rejected(change):
    cfg=load_config()
    cfg["reward"]["near_goal_yaw"]={"weight":2.,**change}
    with pytest.raises(ValueError, match="near_goal_yaw"):
        validate_config(cfg)
