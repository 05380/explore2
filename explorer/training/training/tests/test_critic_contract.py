"""Critic-only migration, actor invariance, backend semantics and training resume."""
import copy
import math
import sys
from pathlib import Path
import pytest

torch=pytest.importorskip('torch')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from racer_rmappo.critic_contract import (LEGACY_CRITIC, POSE_CRITIC, critic_version,
    critic_spec, checkpoint_critic, migrate_pose_critic)
from racer_rmappo.isaac_adapter import validate_backend_shapes
from racer_rmappo.isaac_single_backend import IsaacSingleNavigationBackend
from racer_rmappo.trainer import RMAPPOTrainer
from test_navigation_v2 import small_cfg
from test_isaac_single_backend import FakePhysicalProbe, load_isaac_config


def test_pose_backend_exposes_yaw_tilt_and_action_without_changing_actor(tmp_path):
    cfg=small_cfg(tmp_path); isaac=load_isaac_config()
    old=IsaacSingleNavigationBackend(cfg,isaac,FakePhysicalProbe(isaac)); old.reset()
    cfg=copy.deepcopy(cfg); cfg['critic']={'version':POSE_CRITIC}
    new=IsaacSingleNavigationBackend(cfg,isaac,FakePhysicalProbe(isaac)); new.reset()
    for key,value in old._observation().items():
        assert torch.equal(value,new._observation()[key])
    assert torch.equal(old._critic_state(),new._critic_state()[...,:13])
    initial=new._critic_state().clone()
    new.target_yaw.fill_(1.0)
    changed=new._critic_state()
    assert torch.equal(initial[...,:13],changed[...,:13])
    assert changed[0,0,17].item()==pytest.approx(math.sin(1))
    assert changed[0,0,18].item()==pytest.approx(math.cos(1))
    new.previous_action.copy_(torch.tensor([[[.1,-.2,.3,-.4]]]))
    assert torch.equal(new._critic_state()[...,-4:],new.previous_action)
    roll=.3
    new.last_telemetry['orientation_wxyz']=[math.cos(roll/2),math.sin(roll/2),0,0]
    assert new._critic_state()[0,0,13].item()==pytest.approx(roll)
    obs,state=validate_backend_shapes(new)
    assert state.shape==(1,1,23)
    new.critic_version=LEGACY_CRITIC
    original=new._critic_state
    new._critic_state=lambda: torch.zeros(1,1,23)
    with pytest.raises(ValueError,match='critic state shape'):
        validate_backend_shapes(new)
    new._critic_state=original


def trained_checkpoint(tmp_path):
    cfg=small_cfg(tmp_path/'old');cfg['training']['rollout_seed']=7
    trainer=RMAPPOTrainer(cfg)
    path=trainer.train(8)
    return trainer,torch.load(path,map_location='cpu')


def test_migration_preserves_actor_values_moments_and_learns_new_features(tmp_path):
    old,saved=trained_checkpoint(tmp_path)
    historical=copy.deepcopy(saved)
    historical.pop('critic_spec');historical.pop('optimizer_parameter_names')
    assert checkpoint_critic(historical)==LEGACY_CRITIC
    migrated=migrate_pose_critic(historical)
    assert checkpoint_critic(migrated)==POSE_CRITIC
    for key,value in saved['actor'].items(): assert torch.equal(value,migrated['actor'][key])
    assert saved['config'].get('critic') is None
    cfg=copy.deepcopy(old.cfg);cfg['critic']={'version':POSE_CRITIC};cfg['training']['output_dir']=str(tmp_path/'pose')
    new=RMAPPOTrainer(cfg)
    p=tmp_path/'migrated.pt';torch.save(migrated,p);new.load(p)
    obs,state=old.backend.reset()
    h=old.actor.initial_hidden(1,1,'cpu')
    with torch.no_grad():
        for a,b in zip(old.actor.step(obs,h,True),new.actor.step(obs,h,True)): assert torch.equal(a,b)
        states=torch.randn(11,1,1,13)
        augmented=torch.cat((states,torch.randn(11,1,1,10)),dim=-1)
        assert torch.allclose(old.critic(states),new.critic(augmented),atol=2e-6,rtol=1e-5)
    names=new.optimizer_parameter_names
    pid=names.index('critic.agent_encoder.0.weight')
    previous=saved['optimizer']['state'][pid]
    current=new.optimizer.state[new.critic.agent_encoder[0].weight]
    for key in ('exp_avg','exp_avg_sq'):
        assert torch.equal(current[key][...,:13],previous[key])
        assert torch.count_nonzero(current[key][...,13:])==0
    assert torch.equal(current['step'],previous['step'])
    final=new.train(16)
    assert torch.count_nonzero(new.critic.agent_encoder[0].weight[...,13:])>0
    clone=RMAPPOTrainer(cfg);clone.load(final)
    for key,value in new.critic.state_dict().items(): assert torch.equal(value,clone.critic.state_dict()[key])
    assert clone.agent_transitions==16
    assert clone.evaluate(4)['episode_count']>=1
    with pytest.raises(ValueError,match='explicit migration'):
        old.load(final,load_optimizer=False)


@pytest.mark.parametrize('damage',['fields','width','missing_spec','config'])
def test_inconsistent_pose_checkpoint_rejected(tmp_path,damage):
    old,saved=trained_checkpoint(tmp_path)
    migrated=migrate_pose_critic(saved)
    if damage=='fields': migrated['critic_spec']['fields'][-1]='wrong'
    elif damage=='width': migrated['critic']['agent_encoder.0.weight']=torch.zeros(128,22)
    elif damage=='missing_spec': migrated.pop('critic_spec')
    else: migrated['config']['critic']={'version':LEGACY_CRITIC}
    with pytest.raises(ValueError,match='critic'):
        checkpoint_critic(migrated)


@pytest.mark.parametrize('damage',['moment_shape','parameter_order','group_count'])
def test_unsafe_optimizer_migration_rejected(tmp_path,damage):
    old,saved=trained_checkpoint(tmp_path)
    if damage=='moment_shape': saved['optimizer']['state'][0]['exp_avg']=torch.zeros(999)
    elif damage=='parameter_order': saved['optimizer_parameter_names'].reverse()
    else: saved['optimizer']['param_groups'].append(copy.deepcopy(saved['optimizer']['param_groups'][0]))
    with pytest.raises(ValueError,match='optimizer'):
        migrate_pose_critic(saved)


def test_unknown_version_rejected_and_default_is_legacy():
    assert critic_version({})==LEGACY_CRITIC
    with pytest.raises(ValueError): critic_spec('misspelled')
    with pytest.raises(ValueError): critic_version({'policy':{'version':'hybrid_v1'},'critic':{'version':POSE_CRITIC}})


def test_explicit_rollout_seed_matches_first_actions_across_critic_shapes(tmp_path):
    old,saved=trained_checkpoint(tmp_path)
    paths=[]; records=[]
    for version,checkpoint in ((LEGACY_CRITIC,saved),(POSE_CRITIC,migrate_pose_critic(saved))):
        cfg=copy.deepcopy(old.cfg);cfg['critic']={'version':version};cfg['training']['output_dir']=str(tmp_path/version)
        trainer=RMAPPOTrainer(cfg)
        path=tmp_path/(version+'.pt');torch.save(checkpoint,path);trainer.load(path)
        actions=[]; original_step=trainer.backend.step
        def record(action):
            actions.append(action.detach().clone())
            return original_step(action)
        trainer.backend.step=record
        trainer.train(16)
        records.append(torch.stack(actions))
    assert torch.equal(records[0],records[1])


def test_sampled_suite_reproducible_and_preserves_global_rng(tmp_path):
    from test_curriculum_goals import setup_trainer, suite
    from racer_rmappo.goal_evaluation import evaluate_goal_suite
    trainer=setup_trainer(tmp_path);trainer.backend.max_steps=3
    actions=[]
    for seed in (17,17,29):
        rows=[]
        rng=torch.random.get_rng_state().clone()
        report=evaluate_goal_suite(trainer,suite(),lambda step,info: rows.append(info['diagnostic_snapshot']['action_navigation']),action_seed=seed)
        assert torch.equal(rng,torch.random.get_rng_state())
        assert report['action_mode']=='sampled' and report['episode_count']==2
        assert [r['action_seed'] for r in report['cases']]==[seed,seed+1]
        actions.append(rows)
    assert actions[0]==actions[1] and actions[0]!=actions[2]
    with pytest.raises(ValueError,match='action_seed'):
        evaluate_goal_suite(trainer,suite(),action_seed=-1)
