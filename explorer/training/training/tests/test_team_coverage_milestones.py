"""Intermediate measured-volume bonuses: event ledger, safety, reset and reward units."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.coverage_completion import FirstCoverageMilestones, CoverageCompletion
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config, validate_velocity_exploration_config
from racer_rmappo.velocity_exploration_reward import VelocityExplorationReward, ExplorationPotentialState
from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
from racer_rmappo.velocity_training_diagnostics import log_coverage_milestones
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from racer_rmappo.velocity_long_run import segment_budget, long_run_learning_rate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def config():
    cfg = load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700.yaml')
    cfg['reward']['team_coverage_milestones'] = [dict(coverage=.8,reward=2.),dict(coverage=.85,reward=3.)]
    cfg['reset']['cleared_state'].append('reward_milestones')
    return cfg


def test_oscillation_and_staying_above_threshold_never_repeat_payment():
    tracker = FirstCoverageMilestones(1,[.8,.85])
    events = [tracker.advance([c],[True]).tolist()[0] for c in [.79,.8,.79,.81,.86,.84,.86,.9]]
    assert events == [[False,False],[True,False],[False,False],[False,False],
                      [False,True],[False,False],[False,False],[False,False]]


def test_jump_can_cross_both_without_terminating_or_double_counting_90_percent():
    cfg = config()
    tracker = FirstCoverageMilestones(1,[.8,.85])
    completion = CoverageCompletion(1,.9,cfg['completion'])
    assert tracker.advance([.91],[True]).tolist() == [[True,True]]
    first = completion.advance(torch.tensor([.91]),torch.tensor([100.]),torch.tensor([True]),torch.tensor([False]))
    assert first['first_target'].item() and not first['success'].item()
    assert not tracker.advance([.91],[True]).any()
    assert not completion.advance(torch.tensor([.91]),torch.tensor([101.]),torch.tensor([True]),
                                  torch.tensor([False]))['first_target'].item()


def test_unsafe_crossings_do_not_pay_or_consume_other_worlds_ledger():
    tracker = FirstCoverageMilestones(2,[.8,.85])
    assert tracker.advance([.86,.86],[False,True]).tolist() == [[False,False],[True,True]]
    assert tracker.awarded.tolist() == [[False,False],[True,True]]
    assert tracker.advance([.86,.86],[True,True]).tolist() == [[True,True],[False,False]]


def test_selective_reset_only_rearms_the_new_episode_in_that_world():
    tracker = FirstCoverageMilestones(2,[.8,.85])
    tracker.advance([.9,.9],[True,True])
    tracker.reset_indices([0])
    assert tracker.advance([.86,.86],[True,True]).tolist() == [[True,True],[False,False]]


def transition_args():
    z = torch.zeros(1,2)
    potential = ExplorationPotentialState(z,z,z,z)
    return dict(assigned_new_voxels=z,team_unique_new_voxels=z,assigned_new_free_volume_m3=z,
        team_unique_new_free_volume_m3=z,obstacle_clearance_m=z+10,nearest_peer_center_distance_m=z+10,
        action=torch.zeros(1,2,4),previous_action=torch.zeros(1,2,4),potential_before=potential,
        potential_after=potential,elapsed_seconds=.1,collision=z.bool(),out_of_bounds=z.bool(),terminated=z.bool())


def test_intermediate_and_existing_target_bonuses_have_exact_applied_units_and_components():
    cfg = config();reward = VelocityExplorationReward(cfg['reward'],.99)
    args = transition_args()
    no_events = torch.zeros(1,2,2,dtype=torch.bool)
    base,_ = reward.transition(**args,team_coverage_milestones_first_reached=no_events)
    for events,expected in [([True,False],.5),([False,True],.75),([True,True],1.25)]:
        paid,parts = reward.transition(**args,team_coverage_milestones_first_reached=
            torch.tensor(events)[None,None].expand(1,2,2))
        torch.testing.assert_close(paid-base,torch.full((1,2),expected))
        torch.testing.assert_close(paid,.25*sum(parts.values()))
    combined,parts = reward.transition(**args,team_coverage_milestones_first_reached=~no_events,
                                      team_target_first_reached=torch.ones(1,2,dtype=torch.bool))
    torch.testing.assert_close(combined-base,torch.full((1,2),2.5))
    assert parts['target_milestone'].tolist()==[[5.,5.]]


@pytest.mark.parametrize('failure',['collision','out_of_bounds'])
def test_no_milestone_reward_on_the_failure_step(failure):
    cfg=config();reward=VelocityExplorationReward(cfg['reward'],.99);args=transition_args()
    args[failure]=torch.ones(1,2,dtype=torch.bool)
    _,parts=reward.transition(**args,team_coverage_milestones_first_reached=torch.ones(1,2,2,dtype=torch.bool),
                              team_target_first_reached=torch.ones(1,2,dtype=torch.bool))
    assert not parts['coverage_milestone_80'].any() and not parts['coverage_milestone_85'].any()
    assert not parts['target_milestone'].any()


def test_missing_first_crossing_events_fail_explicitly_instead_of_silent_no_reward():
    reward=VelocityExplorationReward(config()['reward'],.99)
    with pytest.raises(ValueError,match='first-crossing'):
        reward.transition(**transition_args())


@pytest.mark.parametrize('entries',[
    [dict(coverage=.8,reward=2.),dict(coverage=.8,reward=3.)],
    [dict(coverage=.85,reward=2.),dict(coverage=.8,reward=3.)],
    [dict(coverage=.9,reward=2.)], [dict(coverage=.8,reward=-1.)],
    [dict(coverage=.8,reward=float('nan'))], [dict(coverage=float('inf'),reward=2.)],
])
def test_invalid_or_duplicate_completion_thresholds_are_rejected(entries):
    cfg=config();cfg['reward']['team_coverage_milestones']=entries
    with pytest.raises(ValueError,match='coverage milestones'):
        validate_velocity_exploration_config(cfg)


def test_config_requires_reset_manifest_and_unchanged_existing_settings():
    cfg=config();validate_velocity_exploration_config(cfg)
    assert cfg['reward']['team_target_first_reached']==5.
    assert cfg['reward']['total_scale']==.25 and cfg['timing']['episode_seconds']==1800
    cfg['reset']['cleared_state'].remove('reward_milestones')
    with pytest.raises(ValueError,match='cleared_state'):
        validate_velocity_exploration_config(cfg)


def test_evaluation_pause_fingerprint_protects_milestone_ledger(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    tracker=FirstCoverageMilestones(1,[.8,.85])
    backend=SimpleNamespace(coverage_milestones=tracker,probe=SimpleNamespace(controller=None,
        state=lambda **kw:torch.zeros(1,2,13),timing=SimpleNamespace(snapshot=lambda:(1,.1,1,1))))
    before=pause_fingerprint(backend,())
    tracker.advance([.81],[True])
    assert before['coverage_milestones']!=pause_fingerprint(backend,())['coverage_milestones']


def test_actual_event_logging_keeps_pre_reset_episode_and_per_agent_raw_units(tmp_path):
    info=dict(coverage_milestones_first_reached=torch.tensor([[True,False],[False,False]]),
        coverage_milestone_thresholds=torch.tensor([.8,.85]),episode_ids=torch.tensor([3,7]),
        episode_steps=torch.tensor([12340,5678]),whole_map_coverage=torch.tensor([.81,.5]),
        reward_components={'coverage_milestone_80':torch.tensor([[2.,2.],[0.,0.]])})
    log_coverage_milestones(tmp_path,info,300,10)
    event=json.loads((tmp_path/'training_milestones.jsonl').read_text())
    assert event['world']==0 and event['episode_id']==3 and event['duration_s']==1234
    assert event['coverage_threshold']==pytest.approx(.8) and event['raw_reward_per_agent']==[2.,2.]


def test_saved_boundary_continuation_keeps_fresh_lineage_adam_and_exact_700_budget(tmp_path):
    cfg=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700.yaml')
    cfg['training'].update(device='cpu',output_dir=str(tmp_path/'before'))
    before=VelocityMAPPOTrainer(cfg,SimpleNamespace())
    before.actor.action_mean.bias.sum().backward();before.optimizer.step()
    before.update_index=30;before.agent_transitions=30*48*2*256
    path=before.save('u30.pt')
    new=config();new['training'].update(device='cpu',output_dir=str(tmp_path/'after'),long_run_offset_updates=30)
    after=VelocityMAPPOTrainer(new,SimpleNamespace());after.load(path)
    assert after.initialized_from is None and after.update_index==30
    assert after.agent_transitions==737280
    for name,value in before.actor.state_dict().items():
        torch.testing.assert_close(value,after.actor.state_dict()[name],rtol=0,atol=0)
    old=before.optimizer.state[before.actor.action_mean.bias]
    fresh=after.optimizer.state[after.actor.action_mean.bias]
    torch.testing.assert_close(old['exp_avg'],fresh['exp_avg'],rtol=0,atol=0)
    torch.testing.assert_close(old['exp_avg_sq'],fresh['exp_avg_sq'],rtol=0,atol=0)
    assert after.optimizer.param_groups[0]['lr']==pytest.approx(long_run_learning_rate(new['ppo'],30))
    segments=segment_budget(30,737280,670,30,48,2,256)
    assert segments[-1]['global_update']==700 and segments[-1]['agent_transitions']==17203200
    assert segments[-1]['updates']==10
