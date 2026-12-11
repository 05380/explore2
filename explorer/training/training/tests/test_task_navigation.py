from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from racer_rmappo.exploration_mapping import FREE, UNKNOWN
from racer_rmappo.exploration_planning import clearance_mask, astar
from racer_rmappo.task_navigation import (SCHEMA, augment_task_candidates, append_task_phase,
    TaskNavigationActorCritic, TaskNavigationEnv, select_task_navigation_rule)
from racer_rmappo.candidate_policy import stack_observations
from racer_rmappo.candidate_ppo import candidate_components, save_checkpoint, load_checkpoint, update_ppo
from racer_rmappo.outcome_env import OutcomeCandidateEnv
from test_region_tasks import setup
from test_execution_feedback import feedback_observation

CONFIG = dict(version='task_navigation_v1', slots=16, max_positions=4)


def propose(snap=None, *, local_route_m=8., config=CONFIG):
    s,g,a,c,l,b,t=setup()
    if snap is not None:s=snap
    safe=clearance_mask(s,.1,mode='whole_voxel_euclidean')
    batch,audit=augment_task_candidates(s,b,t['position_m'],safe,g,a,c,config,
        clearance_m=.1,bounds=None,local_route_m=local_route_m)
    return s,g,a,b,batch,audit,safe


def test_observed_task_without_any_frontier_still_has_safe_entry_choices():
    s,*_=setup();s.state[:]=FREE
    before=s.state.copy();s,g,a,old,batch,audit,safe=propose(s)
    poses=[p for p in batch.slots if p and p.candidate_id.startswith('task_')]
    assert audit['reachable_task_cells']>0 and audit['proposed_inside_task_poses']>0
    assert 0<len(poses)<=16 and any(p in batch.slots for p in old.slots if p)
    assert batch.continue_valid==old.continue_valid and batch.wait_index==old.wait_index
    assert all(astar(s,(0,0,2.5),p.position_m,.1,safe=safe).status=='OK' for p in poses)
    np.testing.assert_array_equal(before,s.state)


def test_unknown_barrier_never_becomes_a_task_shortcut():
    s,*_=setup();s.state[:]=FREE;s.state[13:15]=UNKNOWN
    s,g,a,_,batch,audit,safe=propose(s)
    assert audit['reachable_task_cells']==0 and audit['proposed_inside_task_poses']==0
    poses=[p for p in batch.slots if p and p.candidate_id.startswith('task_')]
    assert poses and all(not g.point_inside(p.position_m,a) for p in poses)
    assert all(s.spec.index(p.position_m)[0]<13 for p in poses)


def test_distant_task_produces_local_route_nodes_and_position_budget_is_exact():
    s,*_=setup();s.state[:]=FREE
    s,g,a,_,batch,audit,safe=propose(s,local_route_m=1.5,config=dict(CONFIG,max_positions=1,slots=4))
    poses=[p for p in batch.slots if p and p.candidate_id.startswith('task_')]
    assert len(poses)==4 and len({p.position_m for p in poses})==1
    assert all(p.path_length_m<=1.5 and p.source=='task_route_node' for p in poses)
    assert audit['reachable_task_cells']>0 and audit['proposed_inside_task_poses']==0


def test_phase_is_frozen_visible_and_does_not_change_action_space():
    old=feedback_observation();a=append_task_phase(old,False);b=append_task_phase(old,True)
    assert a.tensors['ego'].shape==(52,) and b.tensors['ego'][-1]==1
    for key in old.tensors:
        np.testing.assert_array_equal(old.tensors[key],a.tensors[key][:51] if key=='ego' else a.tensors[key])
    with pytest.raises(ValueError):a.tensors['ego'][-1]=1


def test_phase_requires_actual_settled_arrival_inside_and_deduplicates_first_entry(monkeypatch):
    # The base execution loop already checks reference endpoint, speed, yaw and
    # map certification before invoking this hook. Test the additional region test.
    monkeypatch.setattr(OutcomeCandidateEnv,'_on_pose_reached',lambda self:None)
    s,g,a,*_=setup();env=TaskNavigationEnv.__new__(TaskNavigationEnv)
    env.grid=g;env.assignment=a;env.navigation_arrived=False;env.goal_index=3
    env.active=SimpleNamespace(position_m=(2.75,0,2.5));env.state={'position_m':(2.49,0,2.5)}
    env.mapper=SimpleNamespace(episode_id='ep',revision=1);env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=3.))
    env.report={'task_arrivals':[]};env._on_pose_reached();assert not env.navigation_arrived
    env.state['position_m']=(2.75,0,2.5);env._on_pose_reached();env._on_pose_reached()
    assert env.navigation_arrived and len(env.report['task_arrivals'])==1
    env.state['position_m']=(0,0,2.5);env._on_pose_reached();assert env.navigation_arrived
    with pytest.raises(ValueError,match='fixed assignment'):env.set_assignment(replace(a,version=2))


def test_retry_context_uses_observed_navigation_phase():
    env=TaskNavigationEnv.__new__(TaskNavigationEnv);env.navigation_arrived=False
    assert env._view_retry_context()==dict(arrived_at_task=False,task_completion_fraction=0.)
    env.navigation_arrived=True
    assert env._view_retry_context()['arrived_at_task']


def test_rule_commits_and_uses_arrival_phase_only_as_diagnostic_selector():
    o=append_task_phase(feedback_observation(),False)
    tensors=dict(o.tensors);tensors['candidates']=o.tensors['candidates'].copy()
    tensors['candidates'][1,14]=1
    o=replace(o,tensors=tensors)
    action,selection=select_task_navigation_rule(o)
    assert action==1 and selection['reason']=='TRANSIT_REACHABLE_TASK_ENTRY'
    tensors['action_mask']=o.tensors['action_mask'].copy();tensors['action_mask'][-2]=True
    action,selection=select_task_navigation_rule(o)
    assert action==64 and selection['reason']=='COMMIT_CURRENT_GOAL'


def test_v4_ppo_update_and_checkpoint_schema_roundtrip(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(7)
    observations=[append_task_phase(feedback_observation(),bool(i%2)) for i in range(8)]
    model=TaskNavigationActorCritic();inputs=stack_observations(observations)
    with torch.no_grad():d,values=model(inputs);actions=d.sample();logp=d.log_prob(actions)
    cfg=dict(gamma=.99,gae_lambda=.95,epochs=1,minibatch_size=8,clip_ratio=.2,
             value_coef=.5,entropy_coef=.01,max_grad_norm=.5)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    result=update_ppo(model,optimizer,observations,actions,logp,values,torch.zeros(8),
        torch.arange(8).float(),torch.ones(8,dtype=torch.bool),torch.zeros(8,dtype=torch.bool),torch.ones(8),cfg)
    assert result['actor_head_delta_l2']>0
    path=tmp_path/'v4.pt';save_checkpoint(path,model,optimizer,cfg,8,{},dict(task_navigation=CONFIG))
    loaded,meta=load_checkpoint(path,expected_schema=SCHEMA)
    assert meta['task_phase_fields']==('arrived_at_assigned_region',) and meta['task_navigation_protocol']==CONFIG
    with torch.no_grad():p,v=model(inputs);q,w=loaded(inputs)
    torch.testing.assert_close(p.probs,q.probs,atol=0,rtol=0);torch.testing.assert_close(v,w,atol=0,rtol=0)
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path,expected_schema='exploration_region_outcome_ppo_v3')
    assert candidate_components(dict(schema=SCHEMA,region_tasks={},execution_feedback={},task_navigation=CONFIG))[0] is TaskNavigationEnv
    with pytest.raises(ValueError,match='explicit v4'):candidate_components(dict(task_navigation=CONFIG))
