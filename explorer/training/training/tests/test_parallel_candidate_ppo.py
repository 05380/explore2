from copy import deepcopy
import numpy as np
import pytest
import torch
from racer_rmappo.candidate_policy import elapsed_gae,stack_observations,CandidateActorCritic
from racer_rmappo.candidate_ppo import update_ppo
from racer_rmappo.candidate_collector import pack_observation
from test_candidate_ppo import observation,fixture


def test_parallel_gae_matches_independent_episodes_and_never_crosses_workers():
    rewards=torch.tensor([[1.,100.],[2.,200.],[3.,300.],[4.,400.]])
    values=torch.ones_like(rewards)*.3;next_values=values+.1
    terminal=torch.zeros_like(rewards,dtype=torch.bool);terminal[2,1]=True
    timeout=torch.zeros_like(terminal);timeout[1,0]=True
    elapsed=torch.tensor([[1.,1.],[.5,1.],[1.,.25],[1.,1.]])
    fields=[rewards,values,next_values,terminal,timeout,elapsed]
    advantage,returns=elapsed_gae(*fields,.99,.95)
    for i in range(2):
        expected=elapsed_gae(*[x[:,i] for x in fields],.99,.95)
        torch.testing.assert_close(advantage[:,i],expected[0],rtol=0,atol=0)
        torch.testing.assert_close(returns[:,i],expected[1],rtol=0,atol=0)
    changed=rewards.clone();changed[:,1]*=1000
    assert torch.equal(advantage[:,0],elapsed_gae(changed,*fields[1:],.99,.95)[0][:,0])
    assert returns[2,1]==rewards[2,1]  # A true termination has zero bootstrap.
    assert returns[1,0]==pytest.approx(float(rewards[1,0]+.99**.5*next_values[1,0]))


def test_single_worker_update_preserves_original_optimizer_exactly():
    torch.set_num_threads(2);torch.manual_seed(17);a=CandidateActorCritic();b=deepcopy(a)
    oa=torch.optim.Adam(a.parameters(),lr=.0003);ob=torch.optim.Adam(b.parameters(),lr=.0003)
    observations=[observation() for _ in range(8)];cfg=fixture()[-1]['candidate_ppo']
    with torch.no_grad():
        distribution,v=a(stack_observations(observations));actions=distribution.sample();logp=distribution.log_prob(actions)
    args=(observations,actions,logp,v,v+.05,[1.,2.,3.,4.,.1,.2,.3,.4],
          [False]*8,[False,False,True,False,False,False,False,False],[1.]*8,cfg)
    torch.manual_seed(38);old=update_ppo(a,oa,*args)
    torch.manual_seed(38);new=update_ppo(b,ob,*args,trajectory_shape=(8,1))
    assert old==new
    for key,value in a.state_dict().items():assert torch.equal(value,b.state_dict()[key])


def test_parallel_update_uses_time_major_shape_and_rejects_stale_policy(monkeypatch):
    import racer_rmappo.candidate_ppo as module
    torch.manual_seed(14);model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    observations=[observation() for _ in range(8)];cfg=fixture()[-1]['candidate_ppo'];seen=[]
    with torch.no_grad():d,v=model(stack_observations(observations));a=d.sample();lp=d.log_prob(a)
    original=module.elapsed_gae
    def spy(*args):seen.append(args[0].shape);return original(*args)
    monkeypatch.setattr(module,'elapsed_gae',spy)
    fields=(observations,a,lp,v,v,[.1]*8,[False]*8,[False]*8,[1.]*8,cfg)
    result=update_ppo(model,optimizer,*fields,trajectory_shape=(4,2))
    assert seen==[torch.Size([4,2])] and result['actor_head_delta_l2']>0
    with pytest.raises(RuntimeError,match='behavior probabilities changed'):
        update_ppo(model,optimizer,*fields,trajectory_shape=(4,2))


def test_wire_observation_contains_only_copied_actor_input_and_identity():
    o=observation();p=pack_observation(o)
    assert set(p)=={'batch_id','episode_id','map_revision','time_s','tensors'}
    p['tensors']['ego'][:]=999
    assert not np.any(o.tensors['ego']==999)
    assert pack_observation(None) is None
