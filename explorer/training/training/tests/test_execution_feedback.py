from dataclasses import replace
from pathlib import Path
import copy
import math
import numpy as np
import pytest
import torch
import yaml
from test_region_tasks import setup,obs
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FusionResult,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.execution_feedback import ReachabilityLedger,ExecutionRecord,result_features
from racer_rmappo.outcome_policy import OutcomeActorCritic,append_execution_feedback,SCHEMA
from racer_rmappo.candidate_policy import stack_observations
from racer_rmappo.candidate_ppo import save_checkpoint,load_checkpoint,candidate_components,parameter_digest


def measured_record(outcome='OBSERVED'):
    return dict(episode_id='ep',map_revision=1,position_m=(.5,0,2.5),yaw_rad=0.,time_s=0.,duration_s=5.,
        outcome=outcome,accepted_frames=10,valid_ray_fraction=.4,settled_valid_ray_fraction=.2,
        settled_frames=1,new_sensor_voxels=100,resolved_free_support_fraction=.5,newly_connected_volume_m3=.25)


def graph():
    return dict(current_connected_volume_m3=4.25,episode_new_connected_volume_m3=.25,last_new_connected_volume_m3=.25)


def feedback_observation(enabled=True):
    return append_execution_feedback(obs(),[measured_record()],None,graph(),enabled=enabled)


def test_connected_cell_novelty_excludes_initial_and_cannot_be_recredited():
    spec=MapSpec((0,0,0),(5,5,5),.5);state=np.full(spec.shape,FREE,np.int8)
    snap=MapSnapshot(spec,'ep',1,0.,state,np.ones(spec.shape,bool),np.zeros(spec.shape,bool))
    safe=np.zeros(spec.shape,bool);safe[1,1,1]=True;position=spec.center((1,1,1));before=state.copy()
    ledger=ReachabilityLedger(snap,safe,position);assert ledger.total_new==0
    safe[2,1,1]=True;ledger.update(replace(snap,revision=2),safe,position)
    assert ledger.total_new==1 and ledger.summary()['episode_new_connected_volume_m3']==.125
    safe[2,1,1]=False;ledger.update(replace(snap,revision=3),safe,position)
    assert len(ledger.current)==1 and ledger.total_new==1
    safe[2,1,1]=True;ledger.update(replace(snap,revision=4),safe,position)
    assert ledger.total_new==1 and not ledger.last_new
    np.testing.assert_array_equal(snap.state,before)
    with pytest.raises(ValueError,match='stale'):ledger.update(snap,safe,position)
    with pytest.raises(ValueError,match='episode'):ledger.update(replace(snap,episode_id='other',revision=5),safe,position)


def test_actual_support_requires_measured_free_and_frames_are_fresh():
    s,*_=setup();safe=np.zeros(s.spec.shape,bool);cell=s.spec.index((0,0,2.5));safe[cell]=True
    ledger=ReachabilityLedger(s,safe,(0,0,2.5));support=((17,10,5),(17,11,5))
    record=ExecutionRecord('ep',1,(.5,0,2.5),0.,0.,support,0,100)
    record.add_frame(FusionResult(True,'OK',2,50,7,20,1),False)
    record.add_frame(FusionResult(True,'OK',3,0,0,0,0),True)
    record.add_frame(FusionResult(False,'DUPLICATE',3,100,500,500,0),True)
    with pytest.raises(ValueError,match='fresh'):record.add_frame(FusionResult(True,'OK',3,50,0,1,0),True)
    s.state[support[0]]=FREE;s.state[support[1]]=OCCUPIED;s.sensor_seen[support[0]]=True;s.sensor_seen[support[1]]=True
    result=record.summary(replace(s,revision=3),ledger,2.,'NO_VALID_DEPTH')
    assert result['accepted_frames']==2 and result['new_sensor_voxels']==7
    assert result['valid_ray_fraction']==.25 and result['settled_valid_ray_fraction']==0.
    assert result['resolved_free_support_fraction']==.5
    assert result_features(result)[2]==1 and result_features(result)[1]==0
    assert result_features(result)[11]==1  # actually measured a settled invalid frame
    with pytest.raises(ValueError,match='future'):record.summary(s,ledger,2.,'OBSERVED')


def test_unvisited_zero_return_and_unreached_are_distinct():
    missing=result_features(None)
    failed=measured_record('NO_VALID_DEPTH');failed.update(valid_ray_fraction=0,settled_valid_ray_fraction=0,new_sensor_voxels=0)
    interrupted=copy.deepcopy(failed);interrupted.update(outcome='SWITCHED',settled_frames=0)
    a,b=result_features(failed),result_features(interrupted)
    assert not missing.any() and a[0]==b[0]==1
    assert a[2]==1 and a[4]==0 and a[11]==1
    assert b[4]==1 and b[2]==0 and b[11]==0


def test_feedback_appends_without_changing_task_map_candidate_set_or_mask():
    base=obs();result=feedback_observation()
    assert result.tensors['candidates'].shape==(64,32) and result.tensors['ego'].shape==(51,)
    assert result.batch==base.batch
    for k in ('map_patch','task_map','action_mask','present'):
        np.testing.assert_array_equal(result.tensors[k],base.tensors[k])
    np.testing.assert_array_equal(result.tensors['candidates'][:,:20],base.tensors['candidates'])
    np.testing.assert_array_equal(result.tensors['ego'][:28],base.tensors['ego'])
    assert not result.tensors['candidates'][~result.tensors['present'],20:].any()
    with pytest.raises(ValueError):result.tensors['ego'][30]=1
    frozen=result.tensors['candidates'].copy();record=measured_record();append_execution_feedback(base,[record],None,graph());record['new_sensor_voxels']=999
    np.testing.assert_array_equal(frozen,result.tensors['candidates'])


def test_ablation_masks_only_feedback_and_keeps_identical_parameter_initialization():
    enabled,disabled=feedback_observation(),feedback_observation(False)
    np.testing.assert_array_equal(enabled.tensors['candidates'][:,:20],disabled.tensors['candidates'][:,:20])
    np.testing.assert_array_equal(enabled.tensors['action_mask'],disabled.tensors['action_mask'])
    assert disabled.tensors['candidates'][:,20:].sum()==0 and disabled.tensors['ego'][28:].sum()==0
    assert enabled.tensors['ego'][28:].sum()>0
    torch.manual_seed(7);a=OutcomeActorCritic();torch.manual_seed(7);b=OutcomeActorCritic()
    assert parameter_digest(a)==parameter_digest(b)
    outputs=a(stack_observations([enabled]));(outputs[0].log_prob(torch.tensor([0])).sum()+outputs[1].sum()).backward()
    assert a.candidate_encoder[0].weight.grad[:,20:].abs().sum()>0
    assert a.ego_encoder[0].weight.grad[:,28:51].abs().sum()>0


def test_future_cross_episode_feedback_is_rejected():
    for key,value in [('time_s',1.),('map_revision',2),('episode_id','other')]:
        record=measured_record();record[key]=value
        with pytest.raises(ValueError,match='noncausal'):append_execution_feedback(obs(),[record],None,graph())


def test_feedback_policy_retains_permutation_equivariance_and_checkpoint_version(tmp_path):
    model=OutcomeActorCritic();inputs=stack_observations([feedback_observation()]);order=torch.randperm(64)
    permuted={k:v.clone() for k,v in inputs.items()}
    for k in ('candidates','present'):permuted[k]=inputs[k][:,order]
    permuted['action_mask'][:,:64]=inputs['action_mask'][:,order]
    with torch.no_grad():p,v=model(inputs);q,w=model(permuted)
    torch.testing.assert_close(p.probs[:,:64][:,order],q.probs[:,:64],rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(v,w,rtol=1e-5,atol=1e-6)
    path=tmp_path/'v3.pt';save_checkpoint(path,model,torch.optim.Adam(model.parameters()),{},0,{},dict(execution_feedback={'enabled':True}))
    loaded,metadata=load_checkpoint(path,expected_schema=SCHEMA)
    assert parameter_digest(model)==parameter_digest(loaded)
    assert metadata['interface_config']['execution_feedback']['enabled']
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path,expected_schema='exploration_region_candidate_ppo_v2')


def test_feedback_requires_explicit_schema():
    from racer_rmappo.outcome_env import OutcomeCandidateEnv
    assert candidate_components(dict(schema=SCHEMA,region_tasks={},execution_feedback={}))==(OutcomeCandidateEnv,OutcomeActorCritic)
    with pytest.raises(ValueError,match='explicit'):candidate_components(dict(region_tasks={},execution_feedback={}))


def test_instantaneous_wait_result_cannot_retroactively_change_frozen_observation():
    records=[];before=append_execution_feedback(obs(),records,None,graph())
    records.append(measured_record('WAIT'))  # same clock, produced after action
    after=append_execution_feedback(obs(),records,None,graph())
    assert not before.tensors['candidates'][:,20:].any()
    assert after.tensors['candidates'][0,20]==1 and after.tensors['candidates'][0,24]==1
