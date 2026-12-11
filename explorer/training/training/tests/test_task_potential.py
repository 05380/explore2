"""Temporal shaping contract: actual region distance, proper boundaries, no loop credit."""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
import yaml
from racer_rmappo.task_potential import TaskPotential, VERSION
from racer_rmappo.region_tasks import TaskGrid, RegionAssignment
from racer_rmappo.exploration_mapping import MapSpec
from racer_rmappo.outcome_env import OutcomeCandidateEnv
from racer_rmappo.region_env import RegionCandidateEnv
from racer_rmappo.outcome_policy import OutcomeActorCritic
from racer_rmappo.candidate_ppo import candidate_components,save_checkpoint,load_checkpoint

CONFIG=dict(version=VERSION,weight=1.,distance_scale_m=5.)


def test_strict_optional_protocol_and_schema():
    assert TaskPotential.from_config(None,.99) is None
    for config,gamma in [(dict(CONFIG,version='bad'),.99),(dict(CONFIG,predicted_gain=2),.99),
        (dict(CONFIG,weight=True),.99),(dict(CONFIG,weight=-1),.99),
        (dict(CONFIG,distance_scale_m=0),.99),(CONFIG,1.01),(CONFIG,math.nan),(CONFIG,False)]:
        with pytest.raises(ValueError):TaskPotential.from_config(config,gamma)
    with pytest.raises(ValueError,match='schema'):candidate_components(dict(task_potential=CONFIG))


def test_fixed_task_offers_direction_while_whole_room_has_zero_distance():
    grid=TaskGrid(MapSpec((-15.,-15.,0.),(60,60,10),.5),[12,12,1])
    a=RegionAssignment('e','d',1,grid.ids_in_box([2.5,-2.5,0.],[5.,2.5,5.]),0.)
    distances=[grid.distance(p,a) for p in ([0.,0.,2.5],[1.,0.,2.5],[3.,0.,2.5])]
    assert distances==[2.5,1.5,0.]
    full=RegionAssignment('e','d',1,grid.ids_in_box([-5.,-5.,0.],[5.,5.,5.]),0.)
    assert all(grid.distance(p,full)==0 for p in ([0.,0.,2.5],[1.,0.,2.5],[3.,0.,2.5]))


def test_progress_vs_wait_and_actual_duration_discount():
    p=TaskPotential.from_config(CONFIG,.99)
    move,detail=p.transition(2.5,2.,.75,terminated=False)
    wait,_=p.transition(2.5,2.5,.75,terminated=False)
    assert move>wait
    assert move==pytest.approx(.99**.75*.6-.5)
    assert detail['discount']==pytest.approx(.99**.75)
    # A wait inside the task is not a repeated arrival or coverage bonus.
    assert p.transition(0.,0.,1.,terminated=False)[0]==pytest.approx(-.01)


def discounted_return(p,distances,durations,terminal):
    discount=1.;total=0.
    for i,dt in enumerate(durations):
        reward,_=p.transition(distances[i],distances[i+1],dt,terminated=terminal and i==len(durations)-1)
        total+=discount*reward;discount*=p.gamma**dt
    return total,discount


def test_closed_loops_cannot_farm_discounted_return():
    p=TaskPotential.from_config(CONFIG,.99)
    # Different routes, same start/end and wall-clock duration: equal shaping return.
    loop,d=discounted_return(p,[2.5,0.,4.,1.,2.5],[.5,1.5,.75,1.25],False)
    wait,_=discounted_return(p,[2.5,2.5],[4.],False)
    assert loop==pytest.approx(wait)
    assert loop==pytest.approx((d-1.)*.5)
    assert loop<=0


def test_terminal_zero_and_time_limit_bootstrap_are_distinct():
    p=TaskPotential.from_config(CONFIG,.99)
    for path in ([2.5,0.,1.],[2.5,4.,3.]):
        value,_=discounted_return(p,path,[1.,2.],True)
        assert value==pytest.approx(-.5)
    terminal,t=p.transition(2.5,0.,1.,terminated=True)
    truncated,b=p.transition(2.5,0.,1.,terminated=False)
    assert t['successor_potential']==0 and b['successor_potential']==1
    assert terminal==pytest.approx(-.5) and truncated==pytest.approx(.49)


def test_assignment_transfer_rejected_but_new_episode_allowed():
    env=OutcomeCandidateEnv.__new__(OutcomeCandidateEnv)
    env.task_potential=TaskPotential.from_config(CONFIG,.99)
    env.assignment=SimpleNamespace(version=1)
    with pytest.raises(ValueError,match='fixed assignment'):env.set_assignment(object())
    env.assignment=None
    with patch.object(RegionCandidateEnv,'set_assignment',return_value='new episode'):
        assert env.set_assignment(object())=='new episode'
    env.task_potential=None;env.assignment=SimpleNamespace(version=1)
    with patch.object(RegionCandidateEnv,'set_assignment',return_value='legacy transfer'):
        assert env.set_assignment(object())=='legacy transfer'


def test_checkpoints_record_opt_in_and_task_map_size_is_supported(tmp_path):
    torch.set_num_threads(2)
    model=OutcomeActorCritic();optimizer=torch.optim.Adam(model.parameters())
    path=tmp_path/'policy.pt'
    save_checkpoint(path,model,optimizer,dict(gamma=.99),0,{},dict(task_potential=CONFIG))
    _,metadata=load_checkpoint(path,expected_schema=model.policy_schema)
    assert metadata['task_potential_protocol']==CONFIG
    assert 'fixed-assignment potential' in metadata['reward_semantics']
    # Existing actor weights are valid for a finer task grid through adaptive pooling.
    model.eval()
    for n in (6,12):
        encoded=model.task_encoder(torch.zeros(1,4,n,n,1))
        assert torch.isfinite(encoded).all()


def test_training_arms_differ_only_in_potential():
    root=Path(__file__).parents[2]/'configs'
    a=yaml.safe_load((root/'exploration_v3_c1b_outward_task.yaml').read_text())
    b=yaml.safe_load((root/'exploration_v3_c1b_outward_potential.yaml').read_text())
    assert b.pop('task_potential')==CONFIG
    assert a==b and a['candidate_ppo']['total_steps']==30720
    assert 'rule_guidance' not in a['candidate_ppo'] and 'view_retry' not in a
