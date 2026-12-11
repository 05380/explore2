from dataclasses import replace
from types import SimpleNamespace
import copy
import numpy as np
import pytest
import torch
from racer_rmappo.candidate_env import CandidateEnv
from racer_rmappo.candidate_policy import elapsed_gae
from racer_rmappo.vector_candidate import step_synchronized
from racer_rmappo.vector_episode import finish_joint_episode,training_safety_checks
from racer_rmappo.rollout_evidence import transition_successor_fields
from test_candidate_ppo import fixture,observation
from test_successor_evidence import obs


class PhysicalProbe:
    n=4
    def __init__(self):self.timing=SimpleNamespace(physics_time_s=1.);self.calls=0
    def step_trajectories(self,refs):
        self.calls+=1;self.timing.physics_time_s+=.05
        state=fixture()[2]
        return [dict(state,finite=True,collision=False,out_of_bounds=False,speed_mps=0.,
            substeps=[dict(position_m=state['position_m'],tracking_error_m=0.)]) for _ in refs]


def env(probe,i,fail_at):
    snap,_,state,args,config=fixture();e=CandidateEnv.__new__(CandidateEnv)
    e.probe=probe;e.done=False;e.failure=None;e.pending=None;e.phase='train';e.task=config
    e.mapper=SimpleNamespace(episode_id=snap.episode_id,revision=snap.revision,snapshot=lambda:snap)
    e.observe=lambda:replace(observation(),time_s=e.now)
    e.report={k:[] for k in ('decisions','plans','transitions','trace','events')};e.report['episodes']=[{}]
    e.last_observation_wall_s=0.;e.safety_overrides=0;e.controls_per_decision=20;e.control_steps=0;e.high_steps=0
    e.controls_per_frame=1000;e.ppo=config['candidate_ppo'];e.pc=dict(enforce_actual_dynamics=False)
    e.state=state;e.active=None;e.mode='HOLDING';e.margin=.15
    e.trajectory=SimpleNamespace(trajectory_id=f'world_{i}');e._brake=lambda reason:True
    def validate():
        if fail_at is not None and e.control_steps>=fail_at:e.failure='NO_SAFE_BRAKE';return False
        return True
    e._revalidate=validate
    return e


@pytest.mark.parametrize('fail_at',[0,4,19])
def test_real_candidate_generator_accounts_partial_costs_and_peer_truncation(fail_at):
    p=PhysicalProbe();envs=[env(p,i,fail_at if i==3 else None) for i in range(4)]
    rows=step_synchronized(p,envs,[65]*4,['batch']*4)
    rows,sources=finish_joint_episode(envs,rows)
    assert sources==[3] and p.calls==fail_at
    assert all(len(e.report['trace'])==fail_at and len(e.report['transitions'])==1 for e in envs)
    for i,r in enumerate(rows):
        assert r[-1]['elapsed_s']==pytest.approx(fail_at*.05)
        assert r[-1]['reward_components']['time']==pytest.approx(-.02*fail_at*.05)
        assert r[-1]['reward_components']['terminal_failure']==(-10 if i==3 else 0)
        assert r[2]==(i==3) and r[3]==(i!=3)
        if i!=3:assert r[0].time_s==pytest.approx(p.timing.physics_time_s)


def test_zero_duration_requires_an_episode_end_and_never_fabricates_one_second():
    old=obs('one',0,1);nxt=replace(obs('one',1,2),time_s=0.)
    assert transition_successor_fields(old,None,0.,True)['next_observation_time_s']==0.
    assert transition_successor_fields(old,nxt,0.,False,True)['next_observation_valid']
    with pytest.raises(ValueError):transition_successor_fields(old,nxt,0.,False)
    with pytest.raises(ValueError):transition_successor_fields(old,None,-.1,True)


def test_short_and_zero_barriers_discount_actual_time_without_cross_reset_gae():
    reward=torch.tensor([[1.,-10.],[100.,100.]])
    value=torch.tensor([[2.,3.],[0.,0.]])
    next_value=torch.tensor([[4.,999.],[0.,0.]])
    terminal=torch.tensor([[False,True],[True,True]])
    trunc=torch.tensor([[True,False],[False,False]])
    elapsed=torch.tensor([[.2,0.],[1.,1.]])
    advantage,_=elapsed_gae(reward,value,next_value,terminal,trunc,elapsed,.9,.8)
    assert advantage[0,0]==pytest.approx(1+.9**.2*4-2)
    assert advantage[0,1]==-13


def failure_report():
    return dict(checks=dict(no_safety_abort=False,no_collision_or_oob=True,obstacle_gap=True),
        transitions=[dict(terminated=True,truncated=False,successful=False,failure='NO_SAFE_BRAKE',episode_id='one',end_time_s=.2,
            reward_components=dict(terminal_failure=-10.))],
        plans=[dict(kind='BRAKE',episode_id='one',rejected_at_time_s=.2,trajectory=None,certificate=dict(passed=False))])


def test_certified_planning_rejection_not_misreported_as_success_or_physical_pass():
    r=failure_report();assert all(training_safety_checks(r).values())
    assert r['checks']['no_safety_abort'] is False
    for key in ('no_collision_or_oob','obstacle_gap'):
        bad=copy.deepcopy(r);bad['checks'][key]=False
        assert not all(training_safety_checks(bad).values())
    for failure in ('PHYSICAL_SAFETY_EVENT','ACTUAL_DYNAMIC_LIMIT_EXCEEDED','TRACKING_MARGIN_EXCEEDED'):
        bad=copy.deepcopy(r);bad['transitions'][0]['failure']=failure
        assert not all(training_safety_checks(bad).values())
    for field,value in [('trajectory',{}),('certificate',{'passed':True}),('rejected_at_time_s',.3)]:
        bad=copy.deepcopy(r);bad['plans'][0][field]=value
        assert not all(training_safety_checks(bad).values())
