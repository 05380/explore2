"""Late cleanup incentives retain novelty, safety, caps and independent reset."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.coverage_information_gain import (
    coverage_information_gain_settings, coverage_information_gain_multiplier,
)
from racer_rmappo.velocity_exploration_contract import (
    load_velocity_exploration_config, validate_velocity_exploration_config,
)
from racer_rmappo.velocity_exploration_reward import VelocityExplorationReward, ExplorationPotentialState
from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend

ROOT = Path(__file__).resolve().parents[2]
SCHEDULE = dict(version='team_free_volume_before_linear_v1', start_coverage=.8,
                full_coverage=.9, max_multiplier=3.)


def config():
    cfg = load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_milestones1500.yaml')
    cfg['reward']['information_gain_coverage_ramp'] = deepcopy(SCHEDULE)
    return cfg


def inputs(coverage, volume=1.):
    worlds = len(coverage)
    zero = torch.zeros(worlds, 2)
    potential = ExplorationPotentialState(zero, zero, zero, zero)
    return dict(assigned_new_voxels=zero, team_unique_new_voxels=zero,
        assigned_new_free_volume_m3=zero+volume, team_unique_new_free_volume_m3=zero,
        obstacle_clearance_m=zero+10, nearest_peer_center_distance_m=zero+10,
        action=torch.zeros(worlds,2,4), previous_action=torch.zeros(worlds,2,4),
        potential_before=potential, potential_after=potential, elapsed_seconds=.1,
        collision=zero.bool(), out_of_bounds=zero.bool(), terminated=zero.bool(),
        team_coverage_before=torch.tensor(coverage),
        team_coverage_milestones_first_reached=torch.zeros(worlds,2,2,dtype=torch.bool))


def test_continuous_bounded_world_multipliers_and_exact_applied_units():
    cfg = config()
    settings = coverage_information_gain_settings(cfg['reward'])
    coverage = torch.tensor([.1,.8,.825,.85,.875,.9,1.])
    torch.testing.assert_close(coverage_information_gain_multiplier(coverage,settings),
                               torch.tensor([1.,1.,1.5,2.,2.5,3.,3.]))
    reward = VelocityExplorationReward(cfg['reward'],.99)
    paid, parts = reward.transition(**inputs(coverage.tolist()))
    torch.testing.assert_close(.25*(parts['information_gain']+parts['late_information_gain']),
        torch.tensor([.03,.03,.045,.06,.075,.09,.09])[:,None].expand(-1,2))
    torch.testing.assert_close(paid,.25*sum(parts.values()))


def test_below_80_percent_is_exact_legacy_reward_with_identical_other_components():
    cfg=config(); legacy=deepcopy(cfg['reward']);legacy.pop('information_gain_coverage_ramp')
    args=inputs([.3,.8])
    old,old_parts=VelocityExplorationReward(legacy,.99).transition(**args)
    new,new_parts=VelocityExplorationReward(cfg['reward'],.99).transition(**args)
    torch.testing.assert_close(new,old,rtol=0,atol=0)
    assert not new_parts['late_information_gain'].any()
    for name,value in old_parts.items():
        torch.testing.assert_close(new_parts[name],value,rtol=0,atol=0)


def test_no_novel_free_volume_means_no_information_payment_even_above_90_percent():
    reward=VelocityExplorationReward(config()['reward'],.99)
    for coverage in ([.91,.99],[.79,.86],[.99,.81]):
        _,parts=reward.transition(**inputs(coverage,volume=0.))
        assert not parts['information_gain'].any() and not parts['late_information_gain'].any()


def test_multiply_before_cap_keeps_combined_information_at_raw_two_and_applied_half():
    reward=VelocityExplorationReward(config()['reward'],.99)
    _,parts=reward.transition(**inputs([.9,.99],volume=10.))
    torch.testing.assert_close(parts['information_gain'],torch.full((2,2),1.2))
    torch.testing.assert_close(parts['late_information_gain'],torch.full((2,2),.8))
    _,parts=reward.transition(**inputs([.9],volume=100.))
    assert not parts['late_information_gain'].any()
    assert (.25*parts['information_gain']).max().item()==pytest.approx(.5)


@pytest.mark.parametrize('failure',['collision','out_of_bounds'])
def test_one_agent_accident_suppresses_boost_for_its_world_only(failure):
    reward=VelocityExplorationReward(config()['reward'],.99);args=inputs([.9,.9])
    args[failure][0,0]=True
    _,parts=reward.transition(**args)
    assert not parts['late_information_gain'][0].any()
    torch.testing.assert_close(parts['late_information_gain'][1],torch.full((2,),.24))


def test_team_share_is_multiplied_after_its_existing_per_agent_division():
    cfg=config();args=inputs([.85],volume=0.)
    args['team_unique_new_free_volume_m3'].fill_(1./2.)
    _,parts=VelocityExplorationReward(cfg['reward'],.99).transition(**args)
    torch.testing.assert_close(parts['information_gain'],torch.full((1,2),.0024))
    torch.testing.assert_close(parts['late_information_gain'],torch.full((1,2),.0024))


def test_missing_or_per_agent_instead_of_per_world_coverage_fails_explicitly():
    reward=VelocityExplorationReward(config()['reward'],.99);args=inputs([.85])
    args.pop('team_coverage_before')
    with pytest.raises(ValueError,match='pre-observation'):
        reward.transition(**args)
    with pytest.raises(ValueError,match='per world'):
        reward.transition(**args,team_coverage_before=torch.tensor([[.85,.85]]))


@pytest.mark.parametrize('field,value',[
    ('version','unknown'),('start_coverage',.9),('start_coverage',-.1),
    ('full_coverage',1.1),('full_coverage',float('nan')),('max_multiplier',.5),
    ('max_multiplier',float('inf')),
])
def test_invalid_schedule_is_rejected_by_full_config_contract(field,value):
    cfg=config();cfg['reward']['information_gain_coverage_ramp'][field]=value
    with pytest.raises(ValueError,match='information gain coverage ramp'):
        validate_velocity_exploration_config(cfg)


def test_volume_metric_and_completion_target_are_required():
    cfg=config();cfg['reward']['information_gain_coverage_ramp']['full_coverage']=.95
    with pytest.raises(ValueError,match='maximum by the completion target'):
        validate_velocity_exploration_config(cfg)
    cfg=config();cfg['mapping']['evaluation_coverage_metric']='horizontal_columns_v1'
    cfg['mapping']['responsibility_coverage_mode']='horizontal_columns'
    with pytest.raises(ValueError,match='three-dimensional'):
        validate_velocity_exploration_config(cfg)


def test_cached_pre_observation_coverage_is_copied_and_selective_reset_remeasures_current_map():
    backend=object.__new__(VelocityExplorationIsaacBackend)
    backend.reward=SimpleNamespace(coverage_gain_settings=(.8,.9,3.))
    backend.mapper=SimpleNamespace(state=torch.tensor([.85,.88]))
    calls=[]
    def measure(state):
        calls.append(True)
        return {'coverage':state.clone()}
    backend.volume_reference=SimpleNamespace(measure=measure)
    backend._volume_metrics=None
    before=backend._reward_coverage_before()
    backend.mapper.state[:]=torch.tensor([.86,.89])  # this step's later fusion
    torch.testing.assert_close(before,torch.tensor([.85,.88]))
    assert len(calls)==1
    torch.testing.assert_close(backend._reward_coverage_before(),before)
    backend.mapper.state[0]=.01  # only world 0 resets; world 1's map stays
    backend._volume_metrics=None  # same invalidation as the actual reset path
    after_reset=backend._reward_coverage_before()
    torch.testing.assert_close(after_reset,torch.tensor([.01,.89]))
    multiplier=coverage_information_gain_multiplier(after_reset,backend.reward.coverage_gain_settings)
    torch.testing.assert_close(multiplier,torch.tensor([1.,2.8]))
    assert len(calls)==2


def test_prepared_config_keeps_fresh_700_budget_1500_seconds_and_original_safety_settings():
    old=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_milestones1500.yaml')
    new=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_lateinfo1500.yaml')
    assert new['timing']==old['timing'] and new['timing']['episode_seconds']==1500
    assert new['training']['total_agent_transitions']==700*48*2*256
    assert new['training']['evaluation_interval_updates']==30
    assert new['ppo']==old['ppo'] and new['network']==old['network']
    reward=deepcopy(new['reward']);reward.pop('information_gain_coverage_ramp')
    assert reward==old['reward']
