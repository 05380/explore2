from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from racer_rmappo.candidate_policy import CandidateObservation
from racer_rmappo.exploration_planning import CandidateBatch, ObservationPose
from racer_rmappo.region_benchmark import select_region_rule, candidate_opportunities, observation_digest


def observation():
    poses=tuple(ObservationPose(str(i),(float(i+1),0.,2.5),0.,float(i+1),'frontier_view',(0,0,0)) for i in range(3))
    batch=CandidateBatch('batch','ep',1,poses+(None,)*61,False)
    tokens=np.zeros((64,20),np.float32);tokens[:3,4]=1;tokens[:3,5]=.25
    tokens[:3,17]=np.array([1,5,2])/64;tokens[:3,13]=1
    tensors=dict(candidates=tokens,present=np.array([p is not None for p in batch.slots]),
                 action_mask=np.array(batch.action_mask))
    return CandidateObservation(batch,0.,tensors)


def test_rule_uses_regional_information_and_respects_mask():
    o=observation();assert select_region_rule(o)[0]==1
    o.tensors['action_mask'][1]=False
    assert select_region_rule(o)[0]==2
    o.tensors['action_mask'][:-2]=False
    assert select_region_rule(o)[0]==65


def test_rule_commits_until_goal_finishes_and_handles_braking_mask():
    o=observation();o.tensors['action_mask'][64]=True
    assert select_region_rule(o)[0]==64
    o.tensors['action_mask'][:65]=False
    assert select_region_rule(o)[0]==65
    o.tensors['action_mask'][65]=False
    with pytest.raises(ValueError):select_region_rule(o)


def test_repeat_memory_and_route_progress_change_rule_choice():
    o=observation();o.tensors['candidates'][1,8]=.2;o.tensors['candidates'][1,13]=.1
    assert select_region_rule(o)[0]==2
    o.tensors['candidates'][0,16]=.5
    assert select_region_rule(o)[0]==0


def test_opportunity_counts_distinguish_present_from_temporarily_masked():
    o=observation();o.tensors['candidates'][2,16]=.1;o.tensors['action_mask'][2]=False
    d=candidate_opportunities(o,[0,0,2.5],[0,0,2.5],np.array([-2.5,-2.5,.5]),np.array([2.5,2.5,4.5]))
    assert d['present_outside_launch_count']==1 and d['valid_outside_launch_count']==0
    assert d['present_task_progress_count']==1 and d['valid_task_progress_count']==0
    assert d['max_present_excursion_m']==3


def test_digest_ignores_run_identity_but_detects_input_changes():
    o=observation();other=replace(o,batch=replace(o.batch,batch_id='other',episode_id='other'))
    assert observation_digest(o)==observation_digest(other)
    other=observation();other.tensors['candidates'][0,17]+=1
    assert observation_digest(o)!=observation_digest(other)
