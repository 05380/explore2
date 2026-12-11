import copy,hashlib,json,random
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from racer_rmappo.candidate_policy import CandidateActorCritic,SCHEMA
from racer_rmappo.candidate_ppo import parameter_digest,save_checkpoint
from racer_rmappo.vector_checkpoint import learner_contract,save_vector_checkpoint,restore_vector_checkpoint
from racer_rmappo.vector_checkpoint import initialize_scaling_benchmark
from racer_rmappo.vector_checkpoint import initialize_epoch_benchmark
from racer_rmappo.vector_checkpoint import initialize_reviewed_interface_transfer
from racer_rmappo.vector_checkpoint import initialize_reviewed_learning_rate_fork
from racer_rmappo.vector_checkpoint import initialize_reviewed_distribution_transfer
from racer_rmappo.task_completion import TaskCompletionActorCritic,SCHEMA as COMPLETION_SCHEMA


def test_vector_checkpoint_restores_adam_policy_and_rng_with_fresh_episode_contract(tmp_path):
    torch.manual_seed(17);np.random.seed(29);random.seed(41)
    settings={'learning_rate':.001,'total_steps':512,'rollout_steps':128}
    contract=learner_contract({'camera':{'max_depth_m':10}},dict(candidate_ppo=settings),{'gap':1},4)
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    def update(m,o):
        o.zero_grad();sum(p.square().sum() for p in m.parameters()).backward();o.step()
    update(model,optimizer);path=tmp_path/'checkpoint.pt'
    save_vector_checkpoint(path,model,optimizer,settings,512,None,{},contract)
    expected=(torch.rand(4),np.random.random(4),random.random());digest=parameter_digest(model)
    restored,adam,meta=restore_vector_checkpoint(path,copy.deepcopy(contract),SCHEMA)
    assert parameter_digest(restored)==digest and meta['train_steps']==512
    assert meta['native_vector_state']['restart_requires_fresh_episodes']
    assert torch.equal(expected[0],torch.rand(4));np.testing.assert_array_equal(expected[1],np.random.random(4));assert expected[2]==random.random()
    update(model,optimizer);update(restored,adam);assert parameter_digest(model)==parameter_digest(restored)
    assert not (tmp_path/'checkpoint.pt.partial').exists()
    changed=copy.deepcopy(contract);changed['isaac_config']['camera']['max_depth_m']=5
    with pytest.raises(ValueError,match='contract differs'):restore_vector_checkpoint(path,changed,SCHEMA)


def test_native_resume_rejects_legacy_checkpoint_without_rng(tmp_path):
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters());settings={'learning_rate':.001}
    p=tmp_path/'old.pt';save_checkpoint(p,model,optimizer,settings,0)
    contract=learner_contract({},dict(candidate_ppo=settings),{},4)
    with pytest.raises(ValueError,match='RNG checkpoint'):restore_vector_checkpoint(p,contract,SCHEMA)


def test_scaling_fork_keeps_learner_but_cannot_silently_resume_production(tmp_path):
    settings=dict(learning_rate=.0003,total_steps=768,rollout_steps=768,minibatch_size=128,gamma=.99)
    original=learner_contract({'sensor_range':10},dict(candidate_ppo=settings),{'clearance':1},4)
    model=CandidateActorCritic();adam=torch.optim.Adam(model.parameters(),lr=.0003)
    adam.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();adam.step()
    path=tmp_path/'parent.pt';save_vector_checkpoint(path,model,adam,settings,10752,None,{},original)
    expected_rng=torch.rand(8)
    benchmark=copy.deepcopy(original);benchmark.update(num_envs=8,scaling_benchmark='world_count_v1')
    benchmark['task_config']['candidate_ppo']['rollout_steps']=128
    restored,optimizer,meta=initialize_scaling_benchmark(path,benchmark,SCHEMA)
    assert parameter_digest(restored)==parameter_digest(model)
    assert torch.equal(torch.rand(8),expected_rng) and meta['train_steps']==10752
    assert optimizer.state_dict()['param_groups']==adam.state_dict()['param_groups']
    for key,value in adam.state_dict()['state'].items():
        for name,tensor in value.items():assert torch.equal(tensor,optimizer.state_dict()['state'][key][name])
    with pytest.raises(ValueError,match='contract differs'):restore_vector_checkpoint(path,benchmark,SCHEMA)
    child=tmp_path/'benchmark.pt'
    save_vector_checkpoint(child,restored,optimizer,settings,128,None,{},benchmark)
    with pytest.raises(ValueError,match='contract differs'):restore_vector_checkpoint(child,original,SCHEMA)
    with pytest.raises(ValueError,match='production checkpoint'):initialize_scaling_benchmark(child,benchmark,SCHEMA)


@pytest.mark.parametrize('change',['sensor','reward','rate','marker'])
def test_scaling_fork_rejects_unrelated_contract_changes(tmp_path,change):
    settings=dict(learning_rate=.0003,total_steps=768,rollout_steps=768,minibatch_size=128,gamma=.99)
    contract=learner_contract({'sensor_range':10},dict(candidate_ppo=settings),{'clearance':1},4)
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    path=tmp_path/'parent.pt';save_vector_checkpoint(path,model,optimizer,settings,10752,None,{},contract)
    altered=copy.deepcopy(contract);altered.update(num_envs=8,scaling_benchmark='world_count_v1')
    if change=='sensor':altered['isaac_config']['sensor_range']=5
    elif change=='reward':altered['task_config']['candidate_ppo']['gamma']=.995
    elif change=='rate':altered['task_config']['candidate_ppo']['learning_rate']=.001
    else:altered.pop('scaling_benchmark')
    with pytest.raises(ValueError):initialize_scaling_benchmark(path,altered,SCHEMA)


def test_epoch_forks_share_exact_learner_adam_rng_and_reject_unrelated_changes(tmp_path):
    from racer_rmappo.residual_views import DEFAULT_CONFIG
    settings=dict(learning_rate=.0003,total_steps=3072,rollout_steps=768,minibatch_size=128,epochs=4)
    original=learner_contract({'sensor_range':10},dict(candidate_ppo=settings),{'clearance':1},4)
    model=CandidateActorCritic();adam=torch.optim.Adam(model.parameters(),lr=.0003)
    adam.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();adam.step()
    parent=tmp_path/'parent.pt';save_vector_checkpoint(parent,model,adam,settings,19968,None,{},original)
    states=[]
    for epochs in (4,6):
        contract=copy.deepcopy(original);contract['epoch_benchmark']='epochs4vs6_residual_v1'
        contract['task_config']['residual_views']=dict(DEFAULT_CONFIG)
        contract['task_config']['candidate_ppo']['epochs']=epochs
        restored,opt,metadata=initialize_epoch_benchmark(parent,contract,SCHEMA)
        states.append((parameter_digest(restored),opt.state_dict(),torch.rand(8),np.random.random(8),random.random()))
        assert metadata['train_steps']==19968
        with pytest.raises(ValueError,match='contract differs'):restore_vector_checkpoint(parent,contract,SCHEMA)
    assert states[0][0]==states[1][0]==parameter_digest(model)
    torch.testing.assert_close(states[0][1],states[1][1],rtol=0,atol=0)
    assert torch.equal(states[0][2],states[1][2]) and np.array_equal(states[0][3],states[1][3]) and states[0][4]==states[1][4]
    bad=copy.deepcopy(contract);bad['vehicle']['clearance']=.5
    with pytest.raises(ValueError,match='preserve'):initialize_epoch_benchmark(parent,bad,SCHEMA)
    bad=copy.deepcopy(contract);bad['task_config']['candidate_ppo']['epochs']=10
    with pytest.raises(ValueError,match='explicit'):initialize_epoch_benchmark(parent,bad,SCHEMA)
    child=tmp_path/'child.pt';save_vector_checkpoint(child,restored,opt,settings,23040,None,{},contract)
    with pytest.raises(ValueError,match='production'):initialize_epoch_benchmark(child,contract,SCHEMA)


def test_reviewed_interface_transfer_preserves_weights_but_resets_learning_state(tmp_path):
    config_root=Path(__file__).parents[2]/'configs'
    task=yaml.safe_load((config_root/'exploration_v5_task_completion.yaml').read_text())
    cfg=yaml.safe_load((config_root/'exploration_v5_task_completion_isaac.yaml').read_text())
    vehicle=yaml.safe_load((config_root/'exploration_v3_vehicle.yaml').read_text())
    contract=learner_contract(cfg,task,vehicle,4)
    source_contract=copy.deepcopy(contract);source_contract['epoch_benchmark']='epochs4vs6_residual_v1'
    model=TaskCompletionActorCritic();adam=torch.optim.Adam(model.parameters(),lr=task['candidate_ppo']['learning_rate'])
    adam.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();adam.step()
    source=tmp_path/'epoch4.pt'
    save_vector_checkpoint(source,model,adam,task['candidate_ppo'],23040,task['region_tasks'],{},source_contract)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    selection=dict(version='human_directed_working_baseline_v3',selected=True,checkpoint=str(source),
        checkpoint_sha256=digest,train_steps=23040,ppo_epochs=4,decision_hz=1.,
        strict_completion_under_current_map_contract_demonstrated=True,
        continuation_requires_explicit_reviewed_contract_migration=True,
        next_interface=dict(map_classification='margin_hysteresis_v1',task_completion='observed_task_completion_v2',
            view_retry='repeated_zero_progress_cooldown_v2',map_and_completion_status='native_three_fixed_layouts_verified',
            view_retry_status='native_closed_loop_verified'))
    review=tmp_path/'selection.json';review.write_text(json.dumps(selection))
    torch.manual_seed(91);rng=torch.get_rng_state().clone()
    restored,optimizer,origin=initialize_reviewed_interface_transfer(source,contract,COMPLETION_SCHEMA,review)
    assert parameter_digest(restored)==parameter_digest(model) and torch.equal(torch.get_rng_state(),rng)
    assert not optimizer.state and origin['source_train_steps']==23040
    assert not origin['optimizer_restored'] and not origin['rng_restored'] and origin['adaptation_steps_start_at_zero']
    child=tmp_path/'adaptation.pt'
    save_vector_checkpoint(child,restored,optimizer,task['candidate_ppo'],0,task['region_tasks'],{},contract,origin)
    saved=torch.load(child,weights_only=True)
    assert saved['train_steps']==0 and saved['learning_origin']==origin
    resumed,resumed_optimizer,resumed_metadata=restore_vector_checkpoint(child,contract,COMPLETION_SCHEMA)
    assert resumed_metadata['learning_origin']==origin
    continued=tmp_path/'continued.pt'
    save_vector_checkpoint(continued,resumed,resumed_optimizer,task['candidate_ppo'],768,
        task['region_tasks'],{},contract,resumed_metadata['learning_origin'])
    continued_state=torch.load(continued,weights_only=True)
    assert continued_state['train_steps']==768 and continued_state['learning_origin']==origin
    bad=copy.deepcopy(contract);bad['task_config']['map']['classification']['version']='different'
    with pytest.raises(ValueError,match='reviewed interface'):initialize_reviewed_interface_transfer(source,bad,COMPLETION_SCHEMA,review)


def test_reviewed_learning_rate_fork_preserves_learner_moments_and_rng(tmp_path):
    settings=dict(learning_rate=.0003,total_steps=3072,rollout_steps=768,minibatch_size=128,epochs=4)
    contract=learner_contract({'sensor_range':10},dict(candidate_ppo=settings),{'clearance':1},4)
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    optimizer.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();optimizer.step()
    origin=dict(kind='reviewed_map_completion_interface_transfer_v1')
    torch.manual_seed(83);np.random.seed(89);random.seed(97)
    parent=tmp_path/'parent.pt';save_vector_checkpoint(parent,model,optimizer,settings,768,None,{},contract,origin)
    digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    review=tmp_path/'review.json';review.write_text(json.dumps(dict(schema='bounded_interface_adaptation_review_v1',passed=True,
        lineage=dict(resume_checkpoint=str(parent),resume_checkpoint_sha256=digest),
        decision=dict(keep_checkpoint_1_as_working_baseline=True,promote_checkpoint_3=False))))
    target=copy.deepcopy(contract);target['task_config']['candidate_ppo']['learning_rate']=.0001
    expected=(torch.rand(4),np.random.random(4),random.random())
    restored,adam,metadata,new_origin,fork=initialize_reviewed_learning_rate_fork(parent,target,SCHEMA,review)
    assert parameter_digest(restored)==parameter_digest(model) and metadata['train_steps']==768
    assert all(g['lr']==.0001 for g in adam.param_groups)
    assert fork['previous_learning_rate']==.0003 and fork['new_learning_rate']==.0001
    assert fork['optimizer_state_restored'] and fork['rng_restored']
    assert new_origin['adaptation_schedule_forks']==[fork]
    assert torch.equal(expected[0],torch.rand(4));np.testing.assert_array_equal(expected[1],np.random.random(4));assert expected[2]==random.random()
    original_state=optimizer.state_dict()['state'];restored_state=adam.state_dict()['state']
    for key,value in original_state.items():
        for name,tensor in value.items():assert torch.equal(tensor,restored_state[key][name])
    bad=copy.deepcopy(target);bad['vehicle']['clearance']=.5
    with pytest.raises(ValueError,match='preserve'):initialize_reviewed_learning_rate_fork(parent,bad,SCHEMA,review)
    bad_review=tmp_path/'bad.json';bad_review.write_text(json.dumps(dict(schema='bounded_interface_adaptation_review_v1',passed=True,
        lineage=dict(resume_checkpoint=str(parent),resume_checkpoint_sha256=digest),
        decision=dict(keep_checkpoint_1_as_working_baseline=False,promote_checkpoint_3=False))))
    with pytest.raises(ValueError,match='reviewed rejected'):initialize_reviewed_learning_rate_fork(parent,target,SCHEMA,bad_review)


def test_reviewed_distribution_transfer_preserves_weights_and_rejects_reward_change(tmp_path):
    from racer_rmappo.vector_training_distribution import resolve_vector_training_distribution
    config_root=Path(__file__).parents[2]/'configs'
    base_task=yaml.safe_load((config_root/'exploration_v5_task_completion.yaml').read_text())
    task=yaml.safe_load((config_root/'exploration_v5_task_completion_diverse.yaml').read_text())
    cfg=yaml.safe_load((config_root/'exploration_v5_task_completion_isaac.yaml').read_text())
    vehicle=yaml.safe_load((config_root/'exploration_v3_vehicle.yaml').read_text())
    source_contract=learner_contract(cfg,base_task,vehicle,4)
    model=TaskCompletionActorCritic();adam=torch.optim.Adam(model.parameters(),lr=base_task['candidate_ppo']['learning_rate'])
    adam.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();adam.step()
    source=tmp_path/'working.pt';save_vector_checkpoint(source,model,adam,base_task['candidate_ppo'],768,
        base_task['region_tasks'],{},source_contract,dict(kind='reviewed_map_completion_interface_transfer_v1'))
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    selection=tmp_path/'selection.json';selection.write_text(json.dumps(dict(
        schema='current_exploration_working_checkpoint_v1',selected=True,checkpoint=str(source),checkpoint_sha256=digest,
        new_contract_adaptation_steps=768,ppo_epochs=4,decision_hz=1.,strict_fixed_layout_completions=3)))
    runtime,_,distribution=resolve_vector_training_distribution(cfg,task,4)
    target=learner_contract(runtime,task,vehicle,4);target['environment_distribution']=distribution
    restored,optimizer,origin=initialize_reviewed_distribution_transfer(source,target,COMPLETION_SCHEMA,selection)
    assert parameter_digest(restored)==parameter_digest(model) and not optimizer.state
    assert origin['kind']=='reviewed_training_distribution_transfer_v1'
    assert origin['source_train_steps']==768 and origin['adaptation_steps_start_at_zero']
    assert not origin['optimizer_restored'] and not origin['rng_restored']
    bad=copy.deepcopy(target);bad['task_config']['region_tasks']['reward']['assigned_weight']=9.
    with pytest.raises(ValueError,match='responsibilities'):
        initialize_reviewed_distribution_transfer(source,bad,COMPLETION_SCHEMA,selection)
