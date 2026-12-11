"""Measured progress reward accounting, safety-wait exclusions and versioning."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import math
import numpy as np
import pytest
import torch
from racer_rmappo.exploration_reward import MeasuredProgressReward,VERSION
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE
from racer_rmappo.execution_feedback import ReachabilityLedger
from racer_rmappo.outcome_env import OutcomeCandidateEnv
from racer_rmappo.outcome_policy import OutcomeActorCritic
from racer_rmappo.region_policy import region_reward
from racer_rmappo.candidate_ppo import save_checkpoint,load_checkpoint,candidate_components,parameter_digest

CONFIG=dict(version=VERSION,connected_weight_per_m3=.2,voluntary_abandon_cost=.1)


def test_explicit_version_and_legacy_default():
    assert MeasuredProgressReward.from_config(None) is None
    with pytest.raises(ValueError,match='schema'):
        candidate_components(dict(exploration_reward=CONFIG,region_tasks={}))
    for config in ({},dict(CONFIG,version='typo'),dict(CONFIG,predicted_gain=10),dict(CONFIG,connected_weight_per_m3=-1),
                   dict(CONFIG,connected_weight_per_m3=math.inf),dict(CONFIG,voluntary_abandon_cost=True)):
        with pytest.raises(ValueError):MeasuredProgressReward.from_config(config)


def test_reward_preserves_information_and_costs_and_scales_physical_volume():
    original,parts=region_reward(100,200,1.,2.,switched=False,planner_failed=True,safety_override=True,terminated=False)
    before=dict(parts);rule=MeasuredProgressReward.from_config(CONFIG)
    value,new=rule.compose(parts,8,.5,switched=False,wait_abandonments=0)
    assert value==pytest.approx(original+.2) and new['connected_progress']==pytest.approx(.2)
    assert parts==before
    assert rule.compose(parts,64,.25,switched=False,wait_abandonments=0)[0]==pytest.approx(value)
    _,switch=rule.compose(parts,0,.5,switched=True,wait_abandonments=0)
    _,wait=rule.compose(parts,0,.5,switched=False,wait_abandonments=1)
    assert switch['target_switch']==wait['voluntary_wait_abandonment']==-.1
    assert sum(switch.values())==pytest.approx(sum(wait.values()))
    with pytest.raises(ValueError):rule.compose(parts,-1,.5,switched=False,wait_abandonments=0)
    with pytest.raises(ValueError):rule.compose(parts,1,.5,switched=True,wait_abandonments=1)
    with pytest.raises(TypeError):rule.compose(parts,0,.5,switched=False,wait_abandonments=0,predicted_gain=100)


@pytest.mark.parametrize('reason,mode,active,expected',[
    ('WAIT','EXECUTING',True,[0]),('WAIT','IDLE',False,[]),('WAIT','BRAKING',False,[]),('WAIT','HOLDING',False,[]),
    ('MAP_INVALIDATED','EXECUTING',True,[]),('GOAL_TIMEOUT','EXECUTING',True,[]),
    ('PLAN_REJECTED','EXECUTING',True,[]),('SWITCHED','EXECUTING',True,[]),('OBSERVED','EXECUTING',True,[])])
def test_only_voluntary_wait_abandonment_is_added(reason,mode,active,expected):
    env=OutcomeCandidateEnv.__new__(OutcomeCandidateEnv)
    env.progress_reward=MeasuredProgressReward.from_config(CONFIG)
    env.active=SimpleNamespace(position_m=(0.,0.,2.),yaw_rad=0.) if active else None
    env.mode=mode;env.active_feedback=None;env._wait_abandoned_goal_indices=[];env.goal_index=0
    env.report=dict(goals=[dict(status='EXECUTING',completed=False)]);env.history=[];env.observation_attempt=Mock()
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=2.))
    env._finish_active(reason)
    assert env._wait_abandoned_goal_indices==expected
    env._finish_active('WAIT')  # Continuing to wait cannot charge the ended goal again.
    assert env._wait_abandoned_goal_indices==expected


def test_final_map_is_counted_before_reward_and_cannot_be_recredited():
    spec=MapSpec((0.,0.,0.),(5,5,5),.5);state=np.full(spec.shape,FREE,np.int8)
    snap=MapSnapshot(spec,'ep',1,0.,state,np.ones(spec.shape,bool),np.zeros(spec.shape,bool))
    safe=np.zeros(spec.shape,bool);safe[1,1,1]=True;pos=spec.center((1,1,1))
    env=OutcomeCandidateEnv.__new__(OutcomeCandidateEnv);env.progress_reward=MeasuredProgressReward.from_config(CONFIG)
    env.reachability=ReachabilityLedger(snap,safe,pos);env._reward_connected_before=0;env._wait_abandoned_goal_indices=[]
    env.mapper=SimpleNamespace(snapshot=lambda:snap);env._refresh_progress=lambda s:env.reachability.update(s,safe,pos)
    env._step_total=0;env._step_assigned=0;env.region_config=dict(reward=dict(assigned_weight=1.,shared_weight=.2))
    flags=dict(switched=False,planner_failed=False,safety_override=False,terminated=False)
    safe[2,1,1]=True;snap=replace(snap,revision=2,time_s=1.)
    _,parts=env._transition_reward(0,1.,0.,**flags)
    assert parts['connected_progress']==pytest.approx(.025)
    assert env._step_reward_details['first_connected_cells']==1
    # Losing and re-opening the same cell cannot manufacture another bonus.
    env._reward_connected_before=env.reachability.total_new
    safe[2,1,1]=False;snap=replace(snap,revision=3,time_s=2.)
    assert env._transition_reward(0,1.,0.,**flags)[1]['connected_progress']==0
    safe[2,1,1]=True;snap=replace(snap,revision=4,time_s=3.)
    assert env._transition_reward(0,1.,0.,**flags)[1]['connected_progress']==0
    # The old configuration returns exactly the old regional formula.
    env.progress_reward=None
    assert env._transition_reward(0,1.,0.,**flags)==region_reward(0,0,1.,0.,**flags)


def test_checkpoint_records_reward_without_changing_policy_architecture(tmp_path):
    torch.manual_seed(7);model=OutcomeActorCritic();optimizer=torch.optim.Adam(model.parameters())
    path=tmp_path/'policy.pt';save_checkpoint(path,model,optimizer,{},0,{},dict(exploration_reward=CONFIG))
    loaded,metadata=load_checkpoint(path,expected_schema=model.policy_schema)
    assert parameter_digest(model)==parameter_digest(loaded)
    assert metadata['reward_protocol']==CONFIG
    assert VERSION in metadata['reward_semantics']
