from types import SimpleNamespace
import numpy as np
import pytest
from racer_rmappo.vector_episode import finish_joint_episode
from racer_rmappo.rollout_evidence import transition_successor_fields,pack_episode_rollout
from test_successor_evidence import obs


def test_success_in_one_world_only_truncates_peers_without_changing_rewards_or_successors():
    envs=[SimpleNamespace(done=i==1,report={'episodes':[{}]}) for i in range(4)]
    observations=[None if i==1 else obs(f'world{i}',1,i) for i in range(4)]
    rows=[(observations[i],float(i),i==1,False,dict(end_time_s=1.,terminated=i==1,truncated=False,successful=i==1)) for i in range(4)]
    result,sources=finish_joint_episode(envs,rows)
    assert sources==[1] and all(e.done for e in envs)
    assert [r[2] for r in result]==[False,True,False,False]
    assert [r[3] for r in result]==[True,False,True,True]
    for i,r in enumerate(result):
        assert r[0] is observations[i] and r[1]==i and r[-1]['successful']==(i==1)
        if i!=1:assert r[-1]['truncation_reason']=='PEER_EPISODE_RESET_BARRIER'


def test_no_barrier_during_ordinary_steps():
    rows=[(obs('one',1,2),1.,False,False,dict(end_time_s=1.))]
    result,sources=finish_joint_episode([SimpleNamespace(done=False)],rows)
    assert result is rows and sources==[]


def test_terminal_archive_has_explicit_no_successor_and_zero_value(tmp_path):
    old=obs('one',0,0)
    row=dict(observation=old,terminated=True,next_value=0.,**transition_successor_fields(old,None,1.,True))
    data=pack_episode_rollout([row]);np.savez_compressed(tmp_path/'rollout.npz',**data)
    with np.load(tmp_path/'rollout.npz',allow_pickle=False) as d:
        assert not d['next_observation_valid'][0] and d['next_batch_id'][0]=='' and d['next_value'][0]==0
    row['next_value']=4.
    with pytest.raises(ValueError):pack_episode_rollout([row])


def test_peer_timeout_retains_real_final_value_input():
    old,nxt=obs('one',0,0),obs('one',1,7)
    row=dict(observation=old,terminated=False,next_value=7.,**transition_successor_fields(old,nxt,1.,False))
    data=pack_episode_rollout([row]);assert data['next_observation_valid'][0] and data['next_ego'][0,0]==7
    with pytest.raises(ValueError):transition_successor_fields(old,nxt,1.,True)


def test_terminal_value_audit_does_not_evaluate_masked_dummy_tensor():
    from racer_rmappo.rollout_evidence import successor_record
    from test_successor_evidence import ValueModel
    from audit_vector_candidate_ppo import audit_successors
    old,nxt=obs('one',0,0),obs('one',1,7)
    row=dict(observation=old,action=0,episode_id='one',batch_id=old.batch.batch_id,elapsed=1.,truncated=False,
        terminated=True,next_value=0.,**transition_successor_fields(old,None,1.,True))
    data=pack_episode_rollout([row])
    assert audit_successors([data],[0],ValueModel(),[[]])['passed']
    data['next_value'][0]=1.
    assert not audit_successors([data],[0],ValueModel(),[[]])['passed']
