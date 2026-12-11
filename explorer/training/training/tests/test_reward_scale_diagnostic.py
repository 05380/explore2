from copy import deepcopy

import pytest
import torch

from racer_rmappo.storage import generalized_advantage_estimate
from racer_rmappo.velocity_exploration_model import CentralizedTeamTransformerCritic
from racer_rmappo.reward_scale_diagnostic import rescale_critic_head, rescale_rollout_units


@pytest.mark.parametrize('factor', [.25, .5, 1., 2., 4.])
def test_value_unit_conversion_matches_recomputed_gae_without_modifying_original(factor):
    generator=torch.Generator().manual_seed(72)
    rewards=torch.randn(8,2,2,generator=generator)
    values=torch.randn(8,2,2,generator=generator)
    dones=torch.zeros(8,2,2,dtype=torch.bool);dones[3,0]=True
    bootstrap=torch.randn(2,2,generator=generator)
    advantage,returns=generalized_advantage_estimate(rewards,values,dones,bootstrap,.999,.995)
    batch=dict(rewards=rewards,values=values,dones=dones,advantages=advantage,returns=returns)
    converted=rescale_rollout_units(batch,factor)
    expected_advantage,expected_returns=generalized_advantage_estimate(
        rewards*factor,values*factor,dones,bootstrap*factor,.999,.995)
    torch.testing.assert_close(converted['advantages'],expected_advantage)
    torch.testing.assert_close(converted['returns'],expected_returns)
    assert converted['dones'] is dones
    assert batch['returns'] is returns


def test_critic_output_calibration_changes_only_value_units():
    torch.manual_seed(81)
    critic=CentralizedTeamTransformerCritic().eval()
    converted=deepcopy(critic)
    rescale_critic_head(converted,.5)
    state=torch.randn(2,2,32);mapping=torch.randn(2,4,8,16,16)
    with torch.no_grad():
        torch.testing.assert_close(converted(state,mapping),critic(state,mapping)*.5,rtol=1e-5,atol=1e-6)
    for key,value in critic.state_dict().items():
        if key.startswith('value_head.3.'):
            continue
        torch.testing.assert_close(converted.state_dict()[key],value,rtol=0,atol=0)


@pytest.mark.parametrize('factor', [0., -1., float('nan'), float('inf')])
def test_invalid_unit_conversion_rejected(factor):
    with pytest.raises(ValueError):
        rescale_rollout_units({},factor)
