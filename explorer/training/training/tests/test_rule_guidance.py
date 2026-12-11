from copy import deepcopy
import numpy as np
import pytest
import torch
from racer_rmappo.rule_guidance import guidance_coefficient,teacher_targets,guidance_nll
from racer_rmappo.candidate_policy import CandidateActorCritic,stack_observations
from racer_rmappo.candidate_ppo import update_ppo,parameter_digest
from racer_rmappo.candidate_collector import pack_observation
from test_candidate_ppo import observation,fixture
from test_region_feedback_rule import observation as regional_observation,result

OPTIONS=dict(version='measured_feedback_v1',initial_coefficient=.3,decay_steps=3072,max_choice_kl=.1)


def test_guidance_schedule_reaches_zero_without_restart_at_checkpoint():
    settings={'rule_guidance':OPTIONS}
    assert guidance_coefficient({},128)==0
    assert guidance_coefficient(settings,0)==.3
    assert guidance_coefficient(settings,768)==pytest.approx(.225)
    assert guidance_coefficient(settings,1536)==pytest.approx(.15)
    assert guidance_coefficient(settings,3072)==guidance_coefficient(settings,4096)==0
    for options in [dict(OPTIONS,decay_steps=0),dict(OPTIONS,initial_coefficient=float('nan')),dict(OPTIONS,version='oracle')]:
        with pytest.raises(ValueError):guidance_coefficient({'rule_guidance':options},0)


def test_labels_use_current_feedback_and_never_teach_commit_or_forced_choices():
    obs=regional_observation();before={k:v.copy() for k,v in obs.tensors.items()}
    assert teacher_targets([obs]).tolist()==[1]
    assert all(np.array_equal(v,before[k]) for k,v in obs.tensors.items())
    result(obs,1,has_result=1,observed=1,has_settled_frame=1)
    assert teacher_targets([obs]).tolist()==[2]
    obs.tensors['action_mask'][64]=True
    assert teacher_targets([obs]).tolist()==[-1]
    obs.tensors['action_mask'][:]=False;obs.tensors['action_mask'][0]=True;obs.tensors['action_mask'][65]=True
    assert teacher_targets([obs]).tolist()==[-1]


def test_wire_adds_only_observed_candidate_identity_when_opted_in():
    obs=observation();plain=pack_observation(obs);guided=pack_observation(obs,include_candidate_ids=True)
    assert set(guided)-set(plain)=={'candidate_ids'}
    assert guided['candidate_ids']==[p.candidate_id if p else '' for p in obs.batch.slots]
    assert all(np.array_equal(v,guided['tensors'][k]) for k,v in plain['tensors'].items())


def batch(model):
    observations=[observation() for _ in range(16)]
    with torch.no_grad():d,v=model(stack_observations(observations))
    actions=torch.ones(16,dtype=torch.long)
    # Zero advantages isolate the auxiliary objective. Every row is terminal.
    return [observations,actions,d.log_prob(actions),v,torch.zeros(16),v.clone(),torch.ones(16,dtype=torch.bool),torch.zeros(16,dtype=torch.bool),torch.ones(16)]


def test_auxiliary_loss_teaches_label_without_replacing_rollout_actions():
    torch.set_num_threads(2);torch.manual_seed(9);model=CandidateActorCritic()
    settings=fixture()[-1]['candidate_ppo'];settings.update(epochs=8,value_coef=0.,entropy_coef=0.,rule_guidance=OPTIONS)
    data=batch(model);saved_actions=data[1].clone();saved_logp=data[2].clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    r=update_ppo(model,optimizer,*data,settings,guidance_actions=np.zeros(16,dtype=np.int64),guidance_coefficient=.3)
    assert r['teacher_nll_after']<r['teacher_nll_before']
    assert r['exact_choice_kl_after']<=.1+1e-8 and r['guidance_kl_guard_active']
    assert all(group['lr']==.0003 for group in optimizer.param_groups)
    assert r['teacher_choice_count']==16 and r['behavior_logprob_max_error']<2e-5
    assert not r['teacher_actions_executed']
    assert torch.equal(data[1],saved_actions) and torch.equal(data[2],saved_logp)


def test_zero_guidance_matches_original_ppo_parameter_update_exactly():
    torch.manual_seed(7);a=CandidateActorCritic();b=deepcopy(a)
    cfg=fixture()[-1]['candidate_ppo'];data=batch(a);data[5]=torch.arange(16,dtype=torch.float32)
    oa=torch.optim.Adam(a.parameters(),lr=.0003);ob=torch.optim.Adam(b.parameters(),lr=.0003)
    torch.manual_seed(23);update_ppo(a,oa,*data,cfg)
    torch.manual_seed(23);update_ppo(b,ob,*data,dict(cfg,rule_guidance=OPTIONS),guidance_actions=np.zeros(16,dtype=np.int64),guidance_coefficient=0.)
    assert parameter_digest(a)==parameter_digest(b)


def test_invalid_teacher_labels_rejected_before_optimizer_changes():
    torch.manual_seed(8);model=CandidateActorCritic();data=batch(model);digest=parameter_digest(model)
    cfg=dict(fixture()[-1]['candidate_ppo'],rule_guidance=OPTIONS)
    for label in (64,65,20,-2):
        optimizer=torch.optim.Adam(model.parameters())
        with pytest.raises(ValueError):update_ppo(model,optimizer,*data,cfg,guidance_actions=np.full(16,label),guidance_coefficient=.3)
        assert not optimizer.state and parameter_digest(model)==digest
    with pytest.raises(ValueError):update_ppo(model,torch.optim.Adam(model.parameters()),*data,cfg)


def test_no_teacher_rows_has_finite_zero_loss():
    logits=torch.zeros(2,66,requires_grad=True);d=torch.distributions.Categorical(logits=logits)
    masks=torch.zeros(2,66,dtype=torch.bool);masks[:,-1]=True
    loss=guidance_nll(d,[-1,-1],masks);loss.backward()
    assert loss.item()==0 and torch.isfinite(logits.grad).all()
    masks[0,:2]=True;masks[0,-2]=True
    with pytest.raises(ValueError):guidance_nll(d,[0,-1],masks)


def test_large_auxiliary_step_backtracks_and_keeps_exact_kl_budget():
    torch.set_num_threads(2);torch.manual_seed(21);model=CandidateActorCritic()
    options=dict(OPTIONS,max_choice_kl=.02)
    cfg=fixture()[-1]['candidate_ppo'];cfg.update(epochs=4,value_coef=0.,entropy_coef=0.,rule_guidance=options)
    data=batch(model);optimizer=torch.optim.Adam(model.parameters(),lr=.05)
    r=update_ppo(model,optimizer,*data,cfg,guidance_actions=np.zeros(16,dtype=np.int64),guidance_coefficient=.3)
    assert r['guidance_kl_backtracks']>0 and r['guidance_minimum_lr_scale']<1
    assert r['exact_choice_kl_after']<=.02+1e-8
    assert all(group['lr']==.05 for group in optimizer.param_groups)
    # Rejected attempts must not count as accepted Adam updates.
    assert {float(state['step']) for state in optimizer.state.values()}=={float(r['minibatch_updates'])}
