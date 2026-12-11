from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from racer_rmappo.exploration_mapping import FREE,UNKNOWN
from racer_rmappo.task_completion import TaskCompletionMonitor,TaskCompletionEnv,TaskCompletionActorCritic,SCHEMA,FIELDS
from racer_rmappo.task_navigation import append_task_phase,select_task_navigation_rule
from racer_rmappo.candidate_policy import transition_reward,elapsed_gae,stack_observations
from racer_rmappo.candidate_ppo import save_checkpoint,load_checkpoint,candidate_components,update_ppo
from test_region_tasks import setup
from test_execution_feedback import feedback_observation

CFG=dict(version='observed_task_completion_v2',stable_seconds=2.,success_bonus=2.)


def fixture():
    s,g,a,*_=setup();mask=g.mask(a);s.state[mask]=FREE;s.sensor_seen[mask]=True
    m=TaskCompletionMonitor(s,mask,CFG)
    def step(t,*,arrived=True,fresh=True,revision=None):
        return m.update(replace(s,time_s=t,revision=round(t*5)+1 if revision is None else revision),t,arrived=arrived,fresh=fresh)
    return s,mask,m,step


def test_success_requires_arrival_all_sensor_observed_classified_and_two_seconds():
    s,mask,m,step=fixture()
    assert not step(.2,arrived=False)['complete']
    cell=tuple(np.argwhere(mask)[0]);s.sensor_seen[cell]=False;s.trusted_launch[cell]=True
    assert step(.4)['reason']=='UNRESOLVED_VOLUME'  # launch prior is no sensor proof
    s.sensor_seen[cell]=True;s.state[cell]=UNKNOWN
    assert step(.6)['reason']=='UNRESOLVED_VOLUME'  # hit count alone is not classification
    s.state[cell]=FREE
    assert step(.8)['reason']=='CLASSIFICATION_CHANGED'
    assert step(1.)['reason']=='VERIFYING'
    assert not step(2.8)['complete']
    assert step(3.)['complete']


@pytest.mark.parametrize('event',['invalid_frame','same_revision','regression'])
def test_any_gap_or_unknown_regression_restarts_stability(event):
    s,mask,m,step=fixture();step(.2);step(1.2)
    if event=='invalid_frame':status=step(1.4,fresh=False)
    elif event=='same_revision':status=step(1.4,revision=7)
    else:
        s.state[tuple(np.argwhere(mask)[0])]=UNKNOWN;status=step(1.4);s.state[mask]=FREE
    assert not status['complete'] and status['stable_seconds']==0
    assert step(1.6)['stable_seconds']==0
    step(1.8)
    at_36=step(3.6)
    if event=='regression':assert not at_36['complete'] and step(3.8)['complete']
    else:assert at_36['complete']


def test_free_to_occupied_change_restarts_v2_label_stability():
    s,mask,m,step=fixture();step(.2);step(1.2)
    cell=tuple(np.argwhere(mask)[0]);s.state[cell]=1
    changed=step(1.4)
    assert changed['classification_changed'] and changed['reason']=='CLASSIFICATION_CHANGED'
    assert changed['stable_seconds']==0
    assert step(1.6)['stable_seconds']==0
    assert not step(3.4)['complete'] and step(3.6)['complete']


def test_monitor_rejects_epoch_geometry_time_and_stale_revision_and_reset_clears_state():
    s,mask,m,step=fixture();step(.2)
    for bad in [replace(s,episode_id='new'),replace(s,revision=0),replace(s,time_s=2.)]:
        with pytest.raises(ValueError):m.update(bad,1.,arrived=True,fresh=True)
    with pytest.raises(ValueError):step(.2)
    new=TaskCompletionMonitor(replace(s,episode_id='new'),mask,CFG)
    assert not new.status['complete'] and new.status['stable_seconds']==0 and new.last_time is None


def test_safety_wins_over_success_and_old_frame_cannot_terminate():
    _,_,m,step=fixture();step(.2);step(2.2)
    e=TaskCompletionEnv.__new__(TaskCompletionEnv);e.completion=m;e.failure=None
    e.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=2.2))
    assert e._episode_success()
    e.failure='COLLISION';assert not e._episode_success()
    e.failure=None;e.probe.timing.physics_time_s=2.25;assert not e._episode_success()


def test_retry_context_uses_current_observed_completion_fraction():
    e=TaskCompletionEnv.__new__(TaskCompletionEnv);e.navigation_arrived=True
    e.completion=SimpleNamespace(status={'observed_classified_fraction':.998})
    assert e._view_retry_context()==dict(arrived_at_task=True,task_completion_fraction=.998)


def test_success_has_no_failure_cost_and_terminal_bootstrap_ignores_next_episode():
    _,a=transition_reward(0,1,0,terminated=True,successful=True)
    _,b=transition_reward(0,1,0,terminated=True)
    assert a['terminal_failure']==0 and b['terminal_failure']==-10
    adv,ret=elapsed_gae(torch.tensor([2.,1.]),torch.zeros(2),torch.tensor([999.,3.]),
        torch.tensor([True,False]),torch.tensor([False,True]),torch.ones(2),.99,.95)
    torch.testing.assert_close(ret,torch.tensor([2.,3.97]))


def test_v5_ppo_checkpoint_and_rule_phase_index(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(7)
    base=append_task_phase(feedback_observation(),False)
    obs=replace(base,tensors=dict(base.tensors,ego=np.r_[base.tensors['ego'],.7,1.].astype(np.float32)))
    assert select_task_navigation_rule(obs)[1]['reason']==select_task_navigation_rule(base)[1]['reason']
    observations=[obs]*8;inputs=stack_observations(observations);model=TaskCompletionActorCritic()
    with torch.no_grad():d,v=model(inputs);a=d.sample();lp=d.log_prob(a)
    cfg=dict(gamma=.99,gae_lambda=.95,epochs=1,minibatch_size=8,clip_ratio=.2,value_coef=.5,entropy_coef=.01,max_grad_norm=.5)
    opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    result=update_ppo(model,opt,observations,a,lp,v,torch.zeros(8),torch.arange(8).float(),
        torch.ones(8,dtype=torch.bool),torch.zeros(8,dtype=torch.bool),torch.ones(8),cfg)
    assert result['actor_head_delta_l2']>0
    classification=dict(version='margin_hysteresis_v1',free_enter_log_odds=-.2,
        occupied_enter_log_odds=.6,occupied_to_free_log_odds=-.8,free_to_occupied_log_odds=1.2)
    p=tmp_path/'v5.pt';save_checkpoint(p,model,opt,cfg,8,{},
        dict(task_completion=CFG,map_classification=classification))
    loaded,meta=load_checkpoint(p,expected_schema=SCHEMA)
    assert meta['task_completion_fields']==FIELDS and meta['task_completion_protocol']==CFG
    assert meta['interface_config']['map_classification']==classification
    assert meta['map_classification_protocol']==classification
    with torch.no_grad():p,v=model(inputs);q,w=loaded(inputs)
    torch.testing.assert_close(p.probs,q.probs,atol=0,rtol=0);torch.testing.assert_close(v,w,atol=0,rtol=0)
    assert candidate_components(dict(schema=SCHEMA,region_tasks={},execution_feedback={},task_navigation={},task_completion=CFG))[0] is TaskCompletionEnv
    with pytest.raises(ValueError):candidate_components(dict(task_completion=CFG))
