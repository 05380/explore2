from copy import deepcopy

import pytest
import torch

from racer_rmappo.velocity_stability_gate import (
    BRANCH_SCALES, branch_config, verify_pair, verify_loaded_start,
    qualifies, saved_boundary_ready,
)
from racer_rmappo.velocity_long_run import long_run_learning_rate


def config():
    return dict(
        ppo=dict(learning_rate=1.81376e-5, learning_rate_schedule='long_run_warmup_cosine',
                 long_run_schedule=dict(origin_update=74, total_updates=10000, warmup_updates=100,
                                        start_lr=1.81376e-5, peak_lr=1e-4, minimum_lr=1e-5),
                 update_epochs=4, num_steps=256),
        mapping=dict(evaluation_coverage_metric='explorable_free_volume_v1', team_completion_coverage=.9),
        timing=dict(episode_seconds=1200, episode_steps=12000),
        scenario=dict(agents_per_world=3), parallelism=dict(initial_worlds=48),
        reward=dict(collision_terminal=-20, team_complete=20),
        training=dict(seed=0, output_dir='source', total_agent_transitions=99999999))


def pair():
    return {name: branch_config(config(), scale=scale, updates=20,
                               source_transitions=21159936, output_dir=name)
            for name, scale in BRANCH_SCALES.items()}


def learner():
    cfg = config()
    return dict(actor={'weight': torch.tensor([1., 2.])}, critic={'weight': torch.tensor([3.])},
                update_index=574, agent_transitions=21159936,
                flight_model_contract={'model': 'su17'},
                optimizer=dict(state={0: dict(step=torch.tensor(99.), exp_avg=torch.tensor([.1]),
                                              exp_avg_sq=torch.tensor([.4]))},
                               param_groups=[dict(lr=long_run_learning_rate(cfg['ppo'], 574),
                                                  eps=1e-5, betas=(.9, .999), params=[0])]))


def test_paired_rates_share_task_rewards_and_exact_finite_budget():
    configs = pair()
    assert verify_pair(configs)
    for name, cfg in configs.items():
        assert cfg['training']['total_agent_transitions'] == 21159936 + 20*48*3*256
        assert cfg['reward'] == config()['reward']
        assert cfg['timing'] == config()['timing']
        assert cfg['training']['seed'] == 1
    for update in (574, 575, 593, 594):
        assert long_run_learning_rate(configs['reduced_lr']['ppo'], update) == pytest.approx(
            long_run_learning_rate(configs['original_lr']['ppo'], update)*.2)


def test_unrelated_reward_change_invalidates_controlled_comparison():
    configs = pair()
    configs['reduced_lr']['reward']['collision_terminal'] = -40
    with pytest.raises(ValueError, match='outside learning rate'):
        verify_pair(configs)


def test_loaded_config_provenance_paths_do_not_change_training_conditions():
    configs = pair()
    for name, cfg in configs.items():
        cfg['_config_path'] = f'/experiment/{name}/experiment.yaml'
    assert verify_pair(configs)


def test_resume_requires_real_actor_critic_adam_and_active_first_lr():
    source = learner()
    cfg = pair()['reduced_lr']
    actual = deepcopy(source)
    actual['optimizer']['param_groups'][0]['lr'] = long_run_learning_rate(cfg['ppo'], 574)
    assert all(verify_loaded_start(source, actual, cfg).values())
    actual['optimizer']['param_groups'][0]['lr'] = source['optimizer']['param_groups'][0]['lr']
    with pytest.raises(ValueError, match='active_lr_before_first_update'):
        verify_loaded_start(source, actual, cfg)


def test_resetting_adam_moments_is_not_a_fair_lr_fork():
    source = learner(); actual = deepcopy(source)
    cfg = pair()['original_lr']
    actual['optimizer']['state'][0]['exp_avg'].zero_()
    with pytest.raises(ValueError, match='adam_moments_and_steps'):
        verify_loaded_start(source, actual, cfg)


@pytest.mark.parametrize('status,alive,saved,ready', [
    ('running', True, 900, False),
    ('stopped_by_request', True, 1000, False),
    ('stopped_by_request', False, 1000, True),
])
def test_next_isaac_app_waits_for_saved_boundary_and_driver_exit(status, alive, saved, ready):
    assert saved_boundary_ready(dict(status=status, saved_additional_updates=saved),
                                driver_is_alive=alive) is ready


@pytest.mark.parametrize('progress', [
    dict(status='running', saved_additional_updates=900),
    dict(status='failed', saved_additional_updates=1000),
    dict(status='stopped_by_request', saved_additional_updates=900),
])
def test_failed_or_unsaved_driver_does_not_implicitly_start_fork(progress):
    with pytest.raises(RuntimeError):
        saved_boundary_ready(progress, driver_is_alive=False)


def test_safe_high_coverage_is_required_even_when_success_count_is_higher():
    baseline = dict(final_coverage_mean=.89834, success_rate=1/3)
    crash = dict(collision_missions=1, out_of_bounds_missions=0,
                 final_coverage_mean=.94, success_rate=2/3)
    assert not qualifies(crash, baseline)
    safe = dict(crash, collision_missions=0, final_coverage_mean=.901)
    assert qualifies(safe, baseline)
    assert not qualifies(dict(safe, final_coverage_mean=.88), baseline)
    assert not qualifies(dict(safe, out_of_bounds_missions=1), baseline)


@pytest.mark.parametrize('updates', [0, 21, 10000])
def test_gate_cannot_silently_turn_into_long_training(updates):
    with pytest.raises(ValueError):
        branch_config(config(), scale=.2, updates=updates, source_transitions=0, output_dir='unused')
