"""Resume restores policy/Adam/RNG while explicitly restarting simulation episodes."""
import importlib.util
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from racer_rmappo.candidate_policy import CandidateActorCritic
from racer_rmappo.candidate_ppo import save_checkpoint,parameter_digest,update_ppo
from test_candidate_ppo import fixture,training_batch

spec=importlib.util.spec_from_file_location('parallel_trainer',Path(__file__).parents[1]/'scripts/train_candidate_parallel.py')
trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)


@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(17)
    task=fixture()[-1];settings=deepcopy(task['candidate_ppo']);model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    update_ppo(model,optimizer,*training_batch(model),settings)
    interface=dict(camera={'max_depth_m':5.},planning=deepcopy(task['planning']),execution=deepcopy(task['execution']),exploration_reward=None)
    path=tmp_path/'resume.pt';save_checkpoint(path,model,optimizer,settings,128,None,interface)
    data=torch.load(path,weights_only=True);data['parallel_state']={'torch_rng_state':torch.get_rng_state(),'policy_version':1}
    torch.save(data,path)
    return path,model,optimizer,task,settings,interface,data['parallel_state']['torch_rng_state']


def test_resume_matches_next_optimizer_update_and_rng(checkpoint):
    path,old,optimizer,task,settings,interface,rng=checkpoint
    settings=deepcopy(settings);settings['total_steps']+=128
    changed=deepcopy(interface);changed['planning'].update(braking_acceleration_fraction=.5,retain_certified_hold_on_plan_rejection=True,certified_wait_stop_max_s=2.)
    restored,opt,details=trainer.restore_learner(path,settings,task,changed)
    assert parameter_digest(restored)==parameter_digest(old)
    assert torch.equal(torch.get_rng_state(),rng)
    assert details['initial_train_steps']==128 and not details['simulator_state_restored']
    assert set(details['execution_changes'])=={'braking_acceleration_fraction','retain_certified_hold_on_plan_rejection','certified_wait_stop_max_s'}
    batch=training_batch(old)
    torch.set_rng_state(rng);a=update_ppo(old,optimizer,*batch,settings)
    torch.set_rng_state(rng);b=update_ppo(restored,opt,*batch,settings)
    assert a==b and parameter_digest(old)==parameter_digest(restored)


@pytest.mark.parametrize('change',['camera','reward','geometry','learning_rate','view_retry','task_potential','map_classification'])
def test_resume_rejects_silent_learning_or_sensor_contract_changes(checkpoint,change):
    path,_,_,task,settings,interface,_=checkpoint
    interface=deepcopy(interface);settings=deepcopy(settings)
    if change=='camera':interface['camera']['max_depth_m']=10.
    elif change=='reward':interface['exploration_reward']={'version':'different_reward'}
    elif change=='geometry':interface['planning']['tracking_margin_m']=0.
    elif change=='task_potential':interface['task_potential']={'version':'assigned_region_potential_v1'}
    elif change=='view_retry':interface['view_retry']={'version':'failed_view_cooldown_v1'}
    elif change=='map_classification':interface['map_classification']={'version':'margin_hysteresis_v1'}
    else:settings['learning_rate']*=2
    with pytest.raises(ValueError,match='resume'):trainer.restore_learner(path,settings,task,interface)


def test_explicit_transfer_keeps_weights_but_resets_adam_and_preserves_new_rng(checkpoint):
    path,old,old_optimizer,task,settings,interface,_=checkpoint
    settings=deepcopy(settings);settings.update(episode_steps=360,learning_rate=.0001,seed=99)
    interface=deepcopy(interface);interface['camera']['projection_convention']='pixel_centers_v2'
    torch.manual_seed(99);new_rng=torch.get_rng_state().clone()
    model,optimizer,details=trainer.initialize_weights(path,settings,task,interface)
    assert parameter_digest(model)==parameter_digest(old)
    assert old_optimizer.state and not optimizer.state
    assert optimizer.param_groups[0]['lr']==.0001
    assert torch.equal(torch.get_rng_state(),new_rng)
    assert details['initial_train_steps']==0 and details['source_train_steps']==128
    assert not details['optimizer_restored'] and not details['torch_rng_restored']
    assert details['interface_changes']['camera']['after']['projection_convention']=='pixel_centers_v2'
    assert details['source_training_config']['episode_steps']!=360
    with pytest.raises(ValueError,match='resume'):
        trainer.restore_learner(path,settings,task,interface)


@pytest.mark.parametrize('corruption',['schema','action','nonfinite'])
def test_explicit_transfer_rejects_incompatible_or_invalid_weights(checkpoint,corruption):
    path,_,_,task,settings,interface,_=checkpoint
    data=torch.load(path,weights_only=True)
    if corruption=='schema':data['schema']='velocity_policy'
    elif corruption=='action':data['action_semantics']='velocity'
    else:next(iter(data['model'].values())).fill_(float('nan'))
    torch.save(data,path)
    with pytest.raises(ValueError):trainer.initialize_weights(path,settings,task,interface)


def test_transfer_lineage_survives_later_exact_resume(checkpoint,tmp_path):
    path,_,_,task,settings,interface,_=checkpoint
    model,optimizer,origin=trainer.initialize_weights(path,settings,task,interface)
    resumed_path=tmp_path/'after_transfer.pt'
    save_checkpoint(resumed_path,model,optimizer,settings,256,None,interface)
    data=torch.load(resumed_path,weights_only=True)
    data.update(learning_origin=origin,parallel_state={'torch_rng_state':torch.get_rng_state()})
    torch.save(data,resumed_path)
    _,_,details=trainer.restore_learner(resumed_path,settings,task,interface)
    assert details['initial_train_steps']==256 and details['learning_origin']==origin


def test_resume_rejects_removing_previous_optional_reward(checkpoint):
    path,_,_,task,settings,interface,_=checkpoint
    data=torch.load(path,weights_only=True)
    data['interface_config']['task_potential']={'version':'assigned_region_potential_v1','weight':1.,'distance_scale_m':5.}
    torch.save(data,path)
    with pytest.raises(ValueError,match='resume interface changed: task_potential'):
        trainer.restore_learner(path,settings,task,interface)
