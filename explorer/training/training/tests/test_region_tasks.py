from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import CandidateBatch,ObservationPose
from racer_rmappo.native_trajectory import VehicleLimits
from racer_rmappo.region_tasks import TaskGrid,RegionAssignment,EpisodeInformationLedger
from racer_rmappo.region_policy import encode_region_observation,RegionActorCritic,region_reward,SCHEMA
from racer_rmappo.candidate_policy import stack_observations,CandidateActorCritic,SCHEMA as LEGACY_SCHEMA
from racer_rmappo.candidate_ppo import update_ppo,save_checkpoint,load_checkpoint


def setup():
    spec=MapSpec((-5.,-5.,0.),(20,20,12),.5);grid=TaskGrid(spec,(4,4,1))
    state=np.full(spec.shape,UNKNOWN,np.int8);state[:16]=FREE
    snap=MapSnapshot(spec,'ep',1,0.,state,state==FREE,np.zeros_like(state,bool))
    assigned=RegionAssignment('ep','drone_0',1,grid.ids_in_box((2.5,-5,0),(5,5,6)),0.)
    camera=yaml.safe_load((Path(__file__).parents[2]/'configs/isaac_single.yaml').read_text())['camera']
    limits=VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))
    poses=tuple(ObservationPose(str(i),(.5,i*.3,2.5),i*.3,1.,'frontier_view',(16,10+i,5)) for i in range(4))
    batch=CandidateBatch('b','ep',1,poses+(None,)*60,False)
    telemetry=dict(position_m=(0.,0.,2.5),linear_velocity_mps=(0,0,0),yaw_rad=0.,up_z=1.)
    return snap,grid,assigned,camera,limits,batch,telemetry


def obs(assignment=None,**kw):
    s,g,a,c,l,b,t=setup();return encode_region_observation(s,b,t,grid=g,assignment=assignment or a,camera=c,now=0.,limits=l,features={},**kw)


def test_task_partition_covers_every_block_once_with_no_scene_input():
    s,g,*_=setup();owners=[f'drone_{i}' for i in range(16)]
    parts=g.partition(owners,(4,4,1))
    assert len(parts)==16 and all(parts.values())
    assert sorted(i for part in parts.values() for i in part)==list(range(g.count))
    with pytest.raises(ValueError):g.partition(['x','x'],(2,1,1))
    with pytest.raises(ValueError):TaskGrid(s.spec,(3,4,1))
    with pytest.raises(ValueError):g.ids_in_box((2.4,-5,0),(5,5,6))


def test_task_boundaries_are_half_open_and_distance_is_to_union():
    _,g,a,*_=setup()
    assert g.point_inside((2.5,0,2),a) and not g.point_inside((5,0,2),a)
    assert g.distance((0,0,2),a)==2.5
    with pytest.raises(ValueError):g.block_ids([[20,0,0]])
    with pytest.raises(ValueError):g.block_ids([[.5,0,0]])


def test_ledger_credits_voxel_location_not_drone_location_and_never_recredits_transfer():
    s,g,a,*_=setup();s.sensor_seen[:]=False;s.state[:]=UNKNOWN
    s.trusted_launch[10,10,5]=True;s.sensor_seen[19,0,0]=True
    ledger=EpisodeInformationLedger(s,g)
    s.sensor_seen[18,10,5]=True;s.sensor_seen[1,10,5]=True;s.sensor_seen[10,10,5]=True
    s=replace(s,revision=2)
    credit=ledger.consume(s,a)
    assert credit['new_sensor_voxels']==2 and credit['assigned_new_sensor_voxels']==1
    assert credit['outside_task_new_sensor_voxels']==1
    b=replace(a,version=2,task_ids=g.ids_in_box((-5,-5,0),(-2.5,5,6)))
    assert ledger.consume(s,b)['new_sensor_voxels']==0
    s.sensor_seen[2,10,5]=True
    c=ledger.consume(replace(s,revision=3),b)
    assert c['assigned_new_sensor_voxels']==1 and ledger.credited==3


def test_ledger_rejects_silent_reset_stale_geometry_or_epoch():
    s,g,a,*_=setup();ledger=EpisodeInformationLedger(s,g)
    with pytest.raises(ValueError,match='epoch'):ledger.consume(replace(s,episode_id='new'),a)
    with pytest.raises(ValueError,match='revision'):ledger.consume(replace(s,revision=0),a)
    s.sensor_seen[:]=False
    with pytest.raises(ValueError,match='history'):ledger.consume(replace(s,revision=2),a)
    with pytest.raises(ValueError,match='owner'):a.validate(g,'ep','other')
    with pytest.raises(ValueError,match='blocks'):replace(a,task_ids=(0,0)).validate(g,'ep')


def test_region_observation_keeps_outside_transit_choices_and_frozen_identity():
    s,g,a,_,_,batch,_=setup();o=obs()
    assert o.tensors['candidates'].shape==(64,20) and o.tensors['ego'].shape==(28,)
    assert o.tensors['map_patch'].shape==(6,12,12,10) and o.tensors['task_map'].shape==(4,4,4,1)
    np.testing.assert_array_equal(o.tensors['action_mask'],batch.action_mask)
    assert not g.point_inside(batch.slots[0].position_m,a) and o.resolve(0,'b:task_1')==batch.slots[0]
    assert o.tensors['candidates'][0,17]>0  # outside view can see assigned unknown cells
    assert o.tensors['candidates'][0,16]>0  # safe transit toward region remains available
    with pytest.raises(ValueError,match='stale'):obs(replace(a,version=2)).resolve(0,'b:task_1')
    with pytest.raises(ValueError):o.tensors['task_map'][0,0,0,0]=1


def test_assignment_changes_features_not_occupancy_or_action_mask():
    _,g,a,*_=setup();b=replace(a,version=2,task_ids=g.ids_in_box((-5,-5,0),(-2.5,5,6)))
    x,y=obs(),obs(b)
    np.testing.assert_array_equal(x.tensors['map_patch'][:5],y.tensors['map_patch'][:5])
    np.testing.assert_array_equal(x.tensors['task_map'][1:],y.tensors['task_map'][1:])
    np.testing.assert_array_equal(x.tensors['action_mask'],y.tensors['action_mask'])
    assert not np.array_equal(x.tensors['ego'],y.tensors['ego'])
    assert not np.array_equal(x.tensors['task_map'][0],y.tensors['task_map'][0])


def test_region_network_consumes_task_context_and_is_pose_permutation_equivariant():
    torch.manual_seed(8);model=RegionActorCritic().eval();x=stack_observations([obs()]);order=torch.randperm(64)
    y={k:v.clone() for k,v in x.items()}
    for k in ('candidates','present'):y[k]=x[k][:,order]
    y['action_mask'][:,:64]=x['action_mask'][:,order]
    with torch.no_grad():p,v=model(x);q,w=model(y)
    torch.testing.assert_close(p.probs[:,:64][:,order],q.probs[:,:64],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(v,w,atol=1e-6,rtol=1e-5)
    model.zero_grad();model(x)[1].sum().backward()
    assert sum(float(p.grad.abs().sum()) for p in model.task_encoder.parameters())>0


def test_reward_only_reweights_measured_information_no_transfer_or_completion_bonus():
    reward,parts=region_reward(100,150,1,2,assigned_weight=1,shared_weight=.2)
    assert reward==pytest.approx(.2+.06-.02-.04)
    assert set(parts)=={'assigned_information','shared_information','time','travel','target_switch','planner_failure','safety_override','terminal_failure'}
    assert region_reward(0,0,0,0)[0]==0
    with pytest.raises(ValueError):region_reward(20,10,1,0)
    with pytest.raises(TypeError):region_reward(0,0,1,0,transfer_bonus=1)


def test_region_ppo_update_and_schema_checked_checkpoint(tmp_path):
    torch.manual_seed(3);model=RegionActorCritic();observations=[obs() for _ in range(8)]
    settings=yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_region_ppo_smoke.yaml').read_text())['candidate_ppo']
    inputs=stack_observations(observations);actions=torch.tensor([0,1]*4)
    with torch.no_grad():d,values=model(inputs);logp=d.log_prob(actions)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    update=update_ppo(model,optimizer,observations,actions,logp,values,torch.zeros(8),torch.tensor([1.,-1.]*4),
        torch.ones(8,dtype=torch.bool),torch.zeros(8,dtype=torch.bool),torch.ones(8),settings)
    assert update['actor_head_delta_l2']>0
    path=tmp_path/'region.pt';save_checkpoint(path,model,optimizer,settings,8,{'reward':{'assigned_weight':1.,'shared_weight':.2}})
    loaded,ckpt=load_checkpoint(path,expected_schema=SCHEMA)
    assert ckpt['schema']==SCHEMA
    with torch.no_grad():p,v=model(inputs);q,w=loaded(inputs)
    torch.testing.assert_close(p.probs,q.probs,atol=0,rtol=0);torch.testing.assert_close(v,w,atol=0,rtol=0)
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path,expected_schema=LEGACY_SCHEMA)
    old=CandidateActorCritic();save_checkpoint(path,old,torch.optim.Adam(old.parameters()),settings,0)
    with pytest.raises(ValueError,match='incompatible'):load_checkpoint(path,expected_schema=SCHEMA)


def test_live_assignment_transfer_changes_no_map_clock_or_ledger():
    from racer_rmappo.region_env import RegionCandidateEnv
    s,g,a,_,_,_,_=setup();env=RegionCandidateEnv.__new__(RegionCandidateEnv)
    env.grid=g;env.drone_id='drone_0';env.assignment=a;env.pending=obs();env.last_assigned_novelty=50
    env.ledger=EpisodeInformationLedger(s,g);env.mapper=SimpleNamespace(episode_id='ep',revision=1,snapshot=lambda:s)
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=3.));env.report={'assignments':[]};env.phase='eval'
    trajectory=object();env.trajectory=trajectory;before=s.state.copy();seen=env.ledger.seen.copy()
    b=replace(a,version=2,task_ids=g.ids_in_box((-5,-5,0),(-2.5,5,6)),issued_time_s=3.)
    env.set_assignment(b)
    assert env.pending is None and env.now==3 and env.trajectory is trajectory and env.last_assigned_novelty==0
    np.testing.assert_array_equal(s.state,before);np.testing.assert_array_equal(env.ledger.seen,seen)
    assert env.ledger.consume(s,b)['new_sensor_voxels']==0
    with pytest.raises(ValueError,match='stale'):env.set_assignment(a)
    with pytest.raises(ValueError,match='future'):env.set_assignment(replace(b,version=3,issued_time_s=4.))


def test_task_receipt_never_marks_unobserved_space_free():
    s,g,a,*_=setup();context=g.observed_context(s,a)
    assert context[3,3].min()>.7
    # Assigned does not imply observed or complete.
    assert context[0,3].min()==1 and context[1,3].max()<.3
    assert np.allclose(context[1:].sum(axis=0),1.)
