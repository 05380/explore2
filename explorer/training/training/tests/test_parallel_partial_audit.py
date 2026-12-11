"""Live inspection must ignore unpublished batches and detect altered returns."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from racer_rmappo.candidate_policy import CandidateActorCritic, elapsed_gae, stack_observations
from racer_rmappo.candidate_ppo import parameter_digest, save_checkpoint, update_ppo
from test_candidate_ppo import fixture, observation

SPEC=importlib.util.spec_from_file_location('parallel_auditor',Path(__file__).parents[1]/'scripts/audit_parallel_candidate_run.py')
auditor=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(auditor)


def test_entropy_is_conditioned_on_real_target_choices():
    # One target choice, one mandatory WAIT, and one CONTINUE/WAIT decision.
    masks=np.array([[True,True,False,True],[False,False,False,True],[False,False,True,True]])
    logits=torch.zeros((3,4)).masked_fill(~torch.as_tensor(masks),-torch.inf)
    d=Categorical(logits=logits)
    metrics=auditor.decision_diagnostics(d,d,masks,np.array([0,3,2]))
    assert metrics['target_choice_opportunities']==1
    assert metrics['forced_wait_steps']==1
    assert metrics['voluntary_wait_steps']==0
    assert metrics['target_choice_normalized_entropy']==pytest.approx(1.)
    assert metrics['target_choice_entropy']==pytest.approx(np.log(3))
    assert metrics['behavior_entropy_all_steps']<metrics['target_choice_entropy']
    empty=auditor.decision_diagnostics(Categorical(logits=logits[1:]),Categorical(logits=logits[1:]),masks[1:],np.array([3,2]))
    assert empty['target_choice_normalized_entropy'] is None
    json.dumps(empty,allow_nan=False)


@pytest.fixture
def saved_prefix(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(11)
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    cfg=fixture()[-1]['candidate_ppo'];obs=[observation() for _ in range(4)]
    (tmp_path/'checkpoints').mkdir();(tmp_path/'rollouts').mkdir()
    before=parameter_digest(model)
    for name in ('initial_policy.pt','checkpoints/policy_00000.pt'):
        save_checkpoint(tmp_path/name,model,optimizer,cfg,0)
    tensors=stack_observations(obs)
    with torch.no_grad():
        dist,values=model(tensors);actions=dist.sample();logp=dist.log_prob(actions)
    arrays={k:v.numpy() for k,v in tensors.items()}
    arrays.update({'bootstrap__'+k:v.numpy() for k,v in tensors.items()})
    arrays.update(action=actions.numpy(),logp=logp.numpy(),value=values.numpy(),next_value=values.numpy(),
        reward=np.array([.1,.5,.2,.3]),terminated=np.zeros(4,dtype=bool),truncated=np.array([False,False,True,False]),
        elapsed=np.ones(4),worker_id=np.array([0,1,0,1]),policy_version=np.zeros(4,dtype=int),
        trajectory_shape=np.array([2,2]),batch_id=np.array(['a','b','c','d']),episode_id=np.array(['x','y','x','y']))
    fields=['reward','value','next_value','terminated','truncated','elapsed']
    gae_fields=[torch.as_tensor(arrays[k],dtype=torch.bool if k in ('terminated','truncated') else torch.float32).reshape(2,2) for k in fields]
    advantage,returns=elapsed_gae(*gae_fields,cfg['gamma'],cfg['gae_lambda'])
    arrays.update(advantage=advantage.numpy().ravel(),returns=returns.numpy().ravel())
    np.savez_compressed(tmp_path/'rollouts/update_00000.npz',**arrays)
    update=update_ppo(model,optimizer,obs,*[arrays[k] for k in ['action','logp','value','next_value','reward','terminated','truncated','elapsed']],cfg,trajectory_shape=(2,2))
    update['parameter_sha256']=parameter_digest(model)
    save_checkpoint(tmp_path/'checkpoints/policy_00001.pt',model,optimizer,cfg,4)
    status=dict(status='training',passed=False,collection=dict(workers=2,total_steps=8,rollout_per_worker=2),
        settings=cfg,updates=[update],completed_steps=4,initial_model_sha256=before)
    (tmp_path/'run_status.json').write_text(json.dumps(status))
    return tmp_path,arrays


def test_live_audit_ignores_unpublished_incomplete_file_and_native_reports(saved_prefix):
    root,_=saved_prefix
    (root/'rollouts/update_00001.npz').write_bytes(b'writer has not finished this next batch')
    status_before=(root/'run_status.json').read_bytes()
    assert auditor.audit(root,partial=True)==0
    result=json.loads((root/'parallel_partial_audit.json').read_text())
    assert result['passed'] and result['transitions']==4 and result['requested_training_steps']==8
    assert result['partial'] and not result['full_training_complete'] and not result['learning_improvement_proven']
    assert not result['sensor_audits_included']
    assert (root/'run_status.json').read_bytes()==status_before
    assert not (root/'parallel_audit.json').exists()


def test_partial_audit_detects_tampered_rewards_and_gae(saved_prefix):
    root,arrays=saved_prefix
    arrays['reward'][1]+=100
    np.savez_compressed(root/'rollouts/update_00000.npz',**arrays)
    assert auditor.audit(root,partial=True)==2
    result=json.loads((root/'parallel_partial_audit.json').read_text())
    assert 'v0:independent_gae' in result['failures']
    assert 'v0:independent_returns' in result['failures']


def test_partial_audit_cannot_claim_unfinished_sensor_evidence(tmp_path):
    with pytest.raises(ValueError,match='unfinished native/sensor'):
        auditor.audit(tmp_path,partial=True,sensor_audits=True)
