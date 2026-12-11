from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN
from racer_rmappo.exploration_planning import CandidateBatch,ObservationPose
from racer_rmappo.native_trajectory import VehicleLimits
from racer_rmappo.candidate_policy import (encode_observation,stack_observations,CandidateActorCritic,
    elapsed_gae,transition_reward,SCHEMA)
from racer_rmappo.candidate_ppo import update_ppo,save_checkpoint,load_checkpoint


def fixture():
    spec=MapSpec((-5.,-5.,0.),(20,20,12),.5)
    state=np.full(spec.shape,FREE,np.int8);state[16:]=UNKNOWN
    snap=MapSnapshot(spec,'episode',3,1.,state,state==FREE,np.zeros_like(state,bool))
    config=yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_candidate_ppo_smoke.yaml').read_text())
    limits=VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))
    poses=tuple(ObservationPose(str(i),(0.,i*.2,2.5),i*.4,1.,'frontier_view',(16,10+i,5)) for i in range(4))
    batch=CandidateBatch('batch','episode',3,poses+(None,)*60,False)
    telemetry=dict(position_m=(0.,0.,2.5),linear_velocity_mps=(0.,0.,0.),yaw_rad=0.,up_z=1.)
    return snap,batch,telemetry,dict(now=1.,limits=limits,features={}),config


def observation(**kw):
    snap,batch,state,args,_=fixture();args.update(kw)
    return encode_observation(snap,batch,state,**args)


def test_frozen_observation_shapes_and_identity():
    obs=observation()
    assert obs.tensors['candidates'].shape==(64,14)
    assert obs.tensors['ego'].shape==(18,)
    assert obs.tensors['map_patch'].shape==(5,12,12,10)
    assert obs.resolve(0,'batch').candidate_id=='0'
    with pytest.raises(ValueError,match='stale'):obs.resolve(0,'older_batch')
    with pytest.raises(ValueError,match='masked'):obs.resolve(20,'batch')
    with pytest.raises(ValueError):obs.tensors['ego'][0]=2
    with pytest.raises(TypeError):obs.tensors['ego']=np.zeros(18)
    snap,batch,state,args,_=fixture()
    with pytest.raises(ValueError,match='identity'):encode_observation(replace(snap,revision=4),batch,state,**args)


def test_encoder_copies_observed_map_and_prior_is_explicit():
    snap,batch,state,args,_=fixture();snap.trusted_launch[10,10,5]=True
    obs=encode_observation(snap,batch,state,**args)
    assert obs.tensors['map_patch'][4].sum()==1
    saved=obs.tensors['map_patch'].copy();snap.state[:]=UNKNOWN
    np.testing.assert_array_equal(obs.tensors['map_patch'],saved)
    # Scene geometry is not an accepted observation input.
    with pytest.raises(TypeError):encode_observation(snap,batch,state,scene_obstacles=[],**args)


def test_commit_window_and_braking_keep_safe_actions_available():
    snap,batch,state,args,_=fixture();batch=replace(batch,continue_valid=True)
    committed=encode_observation(snap,batch,state,allow_new_goal=False,active=batch.slots[0],**args)
    assert committed.tensors['action_mask'].sum()==2
    assert committed.resolve(64,'batch')=='CONTINUE'
    assert committed.resolve(65,'batch')=='WAIT'
    braking=encode_observation(snap,batch,state,braking=True,**args)
    assert braking.tensors['action_mask'].sum()==1 and braking.resolve(65,'batch')=='WAIT'


def test_attention_is_candidate_permutation_equivariant():
    torch.manual_seed(4);model=CandidateActorCritic().eval();inputs=stack_observations([observation()])
    order=torch.randperm(64);permuted={k:v.clone() for k,v in inputs.items()}
    for key in ('candidates','present'):permuted[key]=inputs[key][:,order]
    permuted['action_mask'][:,:64]=inputs['action_mask'][:,order]
    with torch.no_grad():a,av=model(inputs);b,bv=model(permuted)
    torch.testing.assert_close(a.probs[:,:64][:,order],b.probs[:,:64],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(a.probs[:,64:],b.probs[:,64:],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(av,bv,atol=1e-6,rtol=1e-5)


def test_missing_slots_are_ignored_and_wait_only_has_finite_entropy():
    torch.manual_seed(3);model=CandidateActorCritic();inputs=stack_observations([observation()])
    with torch.no_grad():a,av=model(inputs)
    inputs['candidates'][:,4:]=100.
    with torch.no_grad():b,bv=model(inputs)
    torch.testing.assert_close(a.probs,b.probs);torch.testing.assert_close(av,bv)
    inputs['present'][:]=False;inputs['action_mask'][:]=False;inputs['action_mask'][:,-1]=True
    d,value=model(inputs)
    assert d.probs[0,-1]==1 and torch.isfinite(value).all() and torch.isfinite(d.entropy()).all()
    (value.sum()-d.entropy().sum()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_timeout_bootstraps_final_observation_and_cuts_reset_recursion():
    r=torch.tensor([1.,2.,100.]);v=torch.tensor([3.,4.,0.]);n=torch.tensor([4.,5.,0.])
    term=torch.tensor([False,False,True]);trunc=torch.tensor([False,True,False]);dt=torch.ones(3)
    adv,ret=elapsed_gae(r,v,n,term,trunc,dt,.9,.8)
    second=2+.9*5-4
    assert adv.tolist()==pytest.approx([1+.9*4-3+.9*.8*second,second,100.])
    assert ret[1]==pytest.approx(6.5)


def test_early_terminal_never_bootstraps_and_elapsed_discount_is_used():
    r=torch.tensor([1.,2.]);v=torch.tensor([3.,4.]);n=torch.tensor([4.,1000.])
    adv,_=elapsed_gae(r,v,n,torch.tensor([False,True]),torch.zeros(2,dtype=torch.bool),torch.tensor([.5,.2]),.81,.64)
    assert adv.tolist()==pytest.approx([1+.9*4-3+.9*.8*(2-4),2-4])


def test_reward_is_measured_information_and_real_costs():
    value,parts=transition_reward(500,1.,2.,switched=True,planner_failed=True)
    assert value==pytest.approx(1-.02-.04-.1-.2)
    assert parts['measured_information']==1
    with pytest.raises(TypeError):transition_reward(0,1,0,predicted_gain=100000)
    assert transition_reward(0,1,0,terminated=True)[0]<-10


def training_batch(model):
    observations=[observation() for _ in range(16)];inputs=stack_observations(observations)
    actions=torch.tensor([0,1]*8)
    with torch.no_grad():d,v=model(inputs);logp=d.log_prob(actions)
    return observations,actions,logp,v,torch.zeros(16),torch.tensor([1.,-1.]*8),torch.ones(16,dtype=torch.bool),torch.zeros(16,dtype=torch.bool),torch.ones(16)


def test_ppo_increases_advantaged_action_and_checkpoint_roundtrips(tmp_path):
    torch.manual_seed(8);model=CandidateActorCritic();settings=fixture()[-1]['candidate_ppo']
    settings.update(epochs=8,entropy_coef=0.,value_coef=0.)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    batch=training_batch(model)
    with torch.no_grad():before=float(model(stack_observations([observation()]))[0].probs[0,0])
    result=update_ppo(model,optimizer,*batch,settings)
    with torch.no_grad():after=model(stack_observations([observation()]))
    assert float(after[0].probs[0,0])>before and result['actor_head_delta_l2']>0
    assert result['behavior_logprob_max_error']<2e-5
    assert result['pose_choice_samples']==16 and result['exact_choice_kl_after']>=0
    assert np.isfinite([result['choice_entropy_before'],result['choice_entropy_after']]).all()
    path=tmp_path/'policy.pt';save_checkpoint(path,model,optimizer,settings,16)
    loaded,metadata=load_checkpoint(path)
    assert metadata['schema']==SCHEMA
    with torch.no_grad():fresh=loaded(stack_observations([observation()]))
    torch.testing.assert_close(after[0].probs,fresh[0].probs,rtol=0,atol=0)
    torch.testing.assert_close(after[1],fresh[1],rtol=0,atol=0)
    torch.save(dict(schema='navigation_v2',model={}),path)
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path)


def test_changed_behavior_probabilities_rejected_before_update():
    model=CandidateActorCritic();settings=fixture()[-1]['candidate_ppo'];batch=list(training_batch(model));batch[2]=batch[2]+.1
    with pytest.raises(RuntimeError,match='behavior probabilities'):
        update_ppo(model,torch.optim.Adam(model.parameters()),*batch,settings)


def test_planning_rejection_never_selects_another_candidate(monkeypatch):
    from racer_rmappo import candidate_env as module
    obs=observation();env=module.CandidateEnv.__new__(module.CandidateEnv)
    snap,batch,state,args,config=fixture()
    env.done=False;env.pending=obs;env.mapper=SimpleNamespace(episode_id=snap.episode_id,revision=snap.revision,snapshot=lambda:snap)
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=1.))
    env.phase='train';env.safety_overrides=0;env.report={k:[] for k in ('decisions','plans','planner_failures','transitions','episodes')}
    env.last_observation_wall_s=0.;env.active=None;env.state=state;env.limits=args['limits'];env.safe=None;env.clearance=1.5;env.bounds=None
    env.continuous_start_recovery=False
    env.task=config
    env.margin=.15;env.pc=config['planning'];env.drone_id='drone_0';env.controls_per_decision=0;env.high_steps=0;env.ppo=config['candidate_ppo']
    env.report['goals']=[];env.report['episodes']=[{}];attempts=[]
    from racer_rmappo.exploration_planning import Route
    def route(snapshot,start,goal,*a,**kw):attempts.append(goal);return Route('NO_PATH',snapshot.revision)
    monkeypatch.setattr(module,'astar',route)
    monkeypatch.setattr(module,'plan_bspline',lambda *a,**kw:(None,{'reason':'NO_PATH'}))
    def brake(reason):env.failure='NO_SAFE_BRAKE';return False
    env._brake=brake
    nxt,reward,terminal,timeout,info=env.step(2,'batch')
    assert attempts==[batch.slots[2].position_m] and terminal and not timeout and nxt is None
    assert info['planner_failed'] and env.report['decisions'][0]['selected_index']==2


def test_wait_builds_certified_brake_from_measured_velocity():
    from racer_rmappo.candidate_env import CandidateEnv
    snap,_,state,args,config=fixture();state=dict(state,linear_velocity_mps=(.15,0.,0.))
    env=CandidateEnv.__new__(CandidateEnv);env.state=state;env.mode='IDLE';env.trajectory=None
    from racer_rmappo.observation_attempt import ObservationAttempt
    env.observation_attempt=ObservationAttempt()
    env.mapper=SimpleNamespace(snapshot=lambda:snap,episode_id=snap.episode_id,revision=snap.revision)
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=1.))
    env.report={'plans':[]};env.active=None;env.goal_index=None;env.limits=args['limits'];env.margin=.15
    env.pc=config['planning'];env.drone_id='drone_0'
    env.bounds=(snap.spec.origin,snap.spec.upper)
    assert env._brake('WAIT') and env.mode=='BRAKING'
    assert env.report['plans'][0]['certificate']['passed']
    np.testing.assert_allclose(env.trajectory.sample(1.).velocity,[.15,0,0],atol=1e-9)
    np.testing.assert_allclose(env.trajectory.sample(env.trajectory.end_time).velocity,0,atol=1e-9)
    old=env.trajectory
    assert env._brake('WAIT') and env.trajectory is old and len(env.report['plans'])==1


def test_new_map_invalidates_hold_before_more_physics(monkeypatch):
    from racer_rmappo import candidate_env as module
    snap,_,state,args,_=fixture();env=module.CandidateEnv.__new__(module.CandidateEnv)
    env.mapper=SimpleNamespace(snapshot=lambda:snap,revision=snap.revision)
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=5.))
    env.trajectory=SimpleNamespace(end_time=2.,trajectory_id='hold',sample=lambda _:SimpleNamespace(position=(0,0,2.5)))
    env.certified_revision=2;env.limits=args['limits'];env.clearance=1.5;env.margin=.15
    env.bounds=(snap.spec.origin,snap.spec.upper)
    env.safety_overrides=0;env.report={'events':[]};env.mapper.episode_id=snap.episode_id
    snap.state[10,10,5]=UNKNOWN
    requests=[]
    def brake(reason):requests.append(reason);return False
    env._brake=brake
    assert not env._revalidate() and requests==['MAP_INVALIDATED']
    assert env.safety_overrides==1 and env.report['events'][0]['time_s']==5.
