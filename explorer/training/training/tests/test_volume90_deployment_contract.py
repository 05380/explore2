from copy import deepcopy

import pytest
import torch

from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,validate_velocity_exploration_config
from racer_rmappo.coverage_completion import CoverageCompletion
from racer_rmappo.velocity_exploration_model import VelocityExplorationActor
from test_velocity_volume95_fresh import CONFIG


def test_future_90_percent_acceptance_can_keep_bounded_cleanup_toward_95_and_100():
    cfg=deepcopy(load_velocity_exploration_config(CONFIG))
    cfg['mapping']['team_completion_coverage']=.9
    cfg['ppo']['value_clip_range']=.2
    validate_velocity_exploration_config(cfg)
    tracker=CoverageCompletion(1,.9,cfg['completion'])
    first=tracker.advance(torch.tensor([.9]),torch.tensor([100.]),torch.tensor([True]),torch.tensor([False]))
    assert first['first_target'].item() and not first['success'].item()
    final=tracker.advance(torch.tensor([.95]),torch.tensor([220.]),torch.tensor([True]),torch.tensor([False]))
    assert final['success'].item() and final['quality'].item()==pytest.approx(.5,abs=1e-6)


@pytest.mark.parametrize('agents,valid',[(2,True),(1,False)])
def test_existing_actor_shape_supports_two_agents_and_one_survivor_with_a_padding_token(agents,valid):
    actor=VelocityExplorationActor()
    observation=dict(depth=torch.ones(1,agents,4,40,64),local_map=torch.zeros(1,agents,5,8,32,32),
        ego=torch.zeros(1,agents,15),task=torch.zeros(1,agents,12),
        neighbors=torch.zeros(1,agents,1,11),neighbor_valid=torch.full((1,agents,1),valid,dtype=torch.bool))
    with torch.no_grad():
        actions,_,_,hidden=actor.step(observation,actor.initial_hidden(1,agents,'cpu'),deterministic=True)
    assert actions.shape==(1,agents,4)
    assert torch.isfinite(actions).all() and torch.isfinite(hidden).all()
