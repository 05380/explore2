from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import torch
from racer_rmappo.candidate_policy import CandidateObservation
from racer_rmappo.rollout_evidence import successor_fields,pack_rollout,successor_record
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from audit_vector_candidate_ppo import audit_successors,OBSERVATION_KEYS


class ValueModel:
    def __call__(self,inputs):return None,inputs['ego'][:,0]


def obs(episode,step,value):
    tensors={k:np.array([value],np.float32) for k in OBSERVATION_KEYS}
    tensors['present']=np.ones(1,bool);tensors['action_mask']=np.ones(1,bool)
    return CandidateObservation(SimpleNamespace(batch_id=f'{episode}:{step}',episode_id=episode,map_revision=step),
        float(step),tensors)


def fixture():
    rows=[];decisions=[]
    for episode in ('world0_epoch0','world0_epoch1'):
        observations=[obs(episode,j,j+(.0 if episode.endswith('0') else 100.)) for j in range(3)]
        for o in observations[:-1]:
            decisions.append(dict(episode_id=episode,time_s=o.time_s,batch=vars(o.batch)))
        for j in range(2):
            old,nxt=observations[j:j+2]
            rows.append(dict(observation=old,action=0,terminated=False,truncated=j==1,elapsed=1.,
                episode_id=episode,batch_id=old.batch.batch_id,next_value=float(nxt.tensors['ego'][0]),
                **successor_fields(old,nxt,1.)))
    decisions += [successor_record(r['observation'],r['successor_observation']) for r in rows]
    return rows,decisions


def test_timeout_successors_roundtrip_and_behavior_value_replay(tmp_path):
    rows,decisions=fixture();data=pack_rollout(rows)
    np.savez_compressed(tmp_path/'rollout.npz',**data)
    with np.load(tmp_path/'rollout.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    result=audit_successors([data],range(4),ValueModel(),[decisions])
    assert result['passed'] and result['timeout_samples']==2 and result['next_value_max_error']==0
    assert data['next_ego'][1,0]==2 and data['ego'][2,0]==100
    assert data['next_episode_id'][1]!=data['episode_id'][2]


@pytest.mark.parametrize('damage',['reset_identity','reset_tensor','wrong_world','wrong_value','wrong_time','missing','ordinary_tensor','timeout_nonvalue_tensor'])
def test_audit_rejects_cross_reset_world_time_or_tensor_corruption(damage):
    rows,decisions=fixture();data=pack_rollout(rows)
    if damage=='reset_identity':data['next_episode_id'][1]=data['episode_id'][2]
    elif damage=='reset_tensor':
        for k in OBSERVATION_KEYS:data['next_'+k][1]=data[k][2]
    elif damage=='wrong_world':data['next_batch_id'][1]='world1_epoch0:2'
    elif damage=='wrong_value':data['next_value'][1]=100
    elif damage=='wrong_time':data['next_observation_time_s'][1]+=1
    elif damage=='missing':del data['next_ego']
    elif damage=='timeout_nonvalue_tensor':data['next_map_patch'][1]=97
    else:data['next_map_patch'][0]=91
    assert not audit_successors([data],range(4),ValueModel(),[decisions])['passed']


@pytest.mark.parametrize('bad',['reset','time','revision','none'])
def test_collector_rejects_invalid_successor_before_archiving(bad):
    old,nxt=obs('world0_epoch0',1,1),obs('world0_epoch0',2,2)
    if bad=='reset':nxt=obs('world0_epoch1',2,2)
    elif bad=='time':nxt=replace(nxt,time_s=99.)
    elif bad=='revision':nxt=replace(nxt,batch=SimpleNamespace(batch_id='bad',episode_id=old.batch.episode_id,map_revision=0))
    else:nxt=None
    with pytest.raises(ValueError):successor_fields(old,nxt,1.)
