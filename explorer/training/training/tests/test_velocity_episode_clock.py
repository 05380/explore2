from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.velocity_exploration_contract import (
    load_velocity_exploration_config, policy_clock_steps, require_policy_clock_compatibility,
    validate_velocity_exploration_config,
)
from racer_rmappo.velocity_coverage_diagnostics import first_episode_summary
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from racer_rmappo.independent_worlds import IndependentWorldEpisodes
from test_velocity_exploration_v1 import THREE_AGENT_CONFIG


def test_extended_world_deadline_preserves_the_old_policy_clock_contract():
    old = load_velocity_exploration_config(THREE_AGENT_CONFIG)
    current = deepcopy(old)
    current['timing'].update(episode_seconds=600., episode_steps=6000,
                             policy_clock_steps=old['timing']['episode_steps'])
    validate_velocity_exploration_config(current)
    require_policy_clock_compatibility(old, current)
    assert policy_clock_steps(current['timing']) == old['timing']['episode_steps']
    del current['timing']['policy_clock_steps']
    with pytest.raises(ValueError, match='policy clock differs'):
        require_policy_clock_compatibility(old, current)
    current['timing']['policy_clock_steps'] = 2.5
    with pytest.raises(ValueError, match='positive integer'):
        validate_velocity_exploration_config(current)


def test_long_episode_resume_preserves_adam_and_does_not_restart_learning_rate(tmp_path):
    cfg = deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['training'].update(device='cpu', output_dir=str(tmp_path/'old'))
    trainer = VelocityMAPPOTrainer(cfg, SimpleNamespace())
    trainer.actor.action_mean.bias.sum().backward()
    trainer.optimizer.step()
    trainer.update_index, trainer.agent_transitions = 74, 2727936
    for group in trainer.optimizer.param_groups:
        group['lr'] = 1.81376e-5
    path = trainer.save('u74.pt')
    new = deepcopy(cfg)
    new['timing'].update(episode_seconds=600., episode_steps=6000,
                         policy_clock_steps=cfg['timing']['episode_steps'])
    new['ppo'].update(learning_rate=1.81376e-5, learning_rate_schedule='constant')
    new['training'].update(output_dir=str(tmp_path/'new'), total_agent_transitions=6000000)
    resumed = VelocityMAPPOTrainer(new, SimpleNamespace())
    resumed.load(path)
    assert resumed.update_index == 74 and resumed.agent_transitions == 2727936
    assert resumed.optimizer.param_groups[0]['lr'] == 1.81376e-5
    old_state = trainer.optimizer.state[trainer.actor.action_mean.bias]
    new_state = resumed.optimizer.state[resumed.actor.action_mean.bias]
    torch.testing.assert_close(new_state['exp_avg'], old_state['exp_avg'], rtol=0, atol=0)
    torch.testing.assert_close(new_state['exp_avg_sq'], old_state['exp_avg_sq'], rtol=0, atol=0)
    del new['timing']['policy_clock_steps']
    incompatible = VelocityMAPPOTrainer(new, SimpleNamespace())
    with pytest.raises(ValueError, match='policy clock differs'):
        incompatible.load(path)


def test_6000_step_world_timeout_does_not_reset_other_worlds():
    episodes = IndependentWorldEpisodes(2, 3, 6000, device='cpu')
    episodes.steps[:] = torch.tensor([5999, 1200])
    _, timeout = episodes.advance()
    assert timeout.tolist() == [True, False]
    episodes.reset_indices([0])
    assert episodes.steps.tolist() == [0, 1201]


def test_first_episode_score_keeps_success_before_reset_and_includes_failed_worlds():
    report = dict(worlds=2, steps=6000, coverage_diagnostics=dict(
        episode_ends=[dict(world=0, episode_id=0, global_step=5000, reason='completed', duration_s=500.,
                           final_whole_map_coverage=.7, final_home_coverage=[.65,.7,.75])],
        final_measurement=dict(episode_ids=[1,0], whole_map_coverage=[.05,.4],
                               region_coverage=[[.05]*3,[.3,.4,.5]])))
    result = first_episode_summary(report)
    assert result['mean_whole_map_coverage'] == pytest.approx(.55)
    assert result['successful_first_episodes'] == 1
    assert result['worlds'][1]['reason'] == 'evaluation_deadline'
    report['coverage_diagnostics']['episode_ends'] = []
    with pytest.raises(ValueError, match='terminal evidence missing'):
        first_episode_summary(report)
