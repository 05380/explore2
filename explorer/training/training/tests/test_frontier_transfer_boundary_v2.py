from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from racer_rmappo.frontier_transfer_reference import transfer_reference
from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap,ResponsibilityScheduler
from racer_rmappo.observed_viewpoint_reference import ObservedViewpointReferenceV2,MODE_V2
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,validate_velocity_exploration_config
from racer_rmappo.velocity_exploration_reward import boundary_outward_cost
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.velocity_reference import require_reference_compatibility

ROOT=Path(__file__).resolve().parents[2]


def setup():
    cfg=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_frontier1600.yaml')
    camera=dict(width=32,height=24,fx=28.,fy=28.,cx=15.5,cy=11.5,forward_axis_body=[1.,0.,0.],
        up_axis_body=[0.,0.,1.],mount_position_body_m=[.25,0.,0.],min_depth_m=.2,max_depth_m=10.)
    mapper=GpuObservedSwarmMap(2,2,camera,size_m=(20.,20.,5.),responsibility_layout='radial_sectors',
        responsibility_regions=2,responsibility_grid=(1,2),responsibility_reference_radius_m=6.,device='cpu')
    mapper.state.fill_(0);mapper.seen_free_voxels.fill_(True)
    lower=torch.tensor([-8.5,-8.5,1.5]);upper=torch.tensor([8.5,8.5,3.5])
    ref=ObservedViewpointReferenceV2(mapper,cfg['vehicle'],settings=cfg['mapping']['viewpoint_reference'],
                                    flight_bounds=(lower,upper))
    state=torch.zeros(2,2,13);state[...,3]=1.;state[...,2]=2.25
    state[:,0,0]=1.;state[:,0,1]=-2.;state[:,1,0]=-1.;state[:,1,1]=2.
    regions=torch.tensor([[0,1],[0,1]]);steps=torch.zeros(2,dtype=torch.long)
    return cfg,mapper,ref,state,regions,steps


def test_global_reference_reaches_beyond_local_radius_through_connected_free_corridor():
    safe=np.ones((80,80),bool);safe[:,40]=False;safe[8:18,40]=True
    heat=np.zeros_like(safe,float);heat[35:45,65:75]=2.
    result=transfer_reference(safe,heat,np.zeros_like(safe,int),np.array([-10.,0.,2.25]),
        origin=np.array([-20.,-20.,0.]),resolution=.5,region=0,lower=np.array([-18.,-18.,1.5]),
        upper=np.array([18.,18.,3.5]),minimum_range_m=12.)
    assert result is not None
    waypoint,destination,kind=result
    assert kind==2 and destination[0]>12.
    assert np.linalg.norm(waypoint[:2]-[-10.,0.])<=5.01
    assert waypoint[0]<0  # The initial reference follows the gate, not through the wall.
    assert np.linalg.norm(destination[:2]-[-10.,0.])>12


def test_failed_neighborhoods_exclude_targets_but_allow_transit():
    safe=np.ones((80,80),bool);heat=np.zeros_like(safe,float);heat[35:45,65:75]=1.
    kwargs=dict(origin=np.array([-20.,-20.,0.]),resolution=.5,region=0,
        lower=np.array([-18.,-18.,1.5]),upper=np.array([18.,18.,3.5]),failures=[[-5.,0.,2.]],failure_radius_m=4.)
    result=transfer_reference(safe,heat,np.zeros_like(safe,int),np.array([-10.,0.,2.25]),**kwargs)
    assert result is not None and result[1][0]>12.
    assert np.linalg.norm(result[0][:2]-[-5.,0.])<4.  # A cold target patch remains traversable.


def test_no_frontier_at_boundary_provides_inward_recovery_instead_of_same_position():
    safe=np.ones((80,80),bool)
    result=transfer_reference(safe,np.zeros_like(safe,float),np.zeros_like(safe,int),
        np.array([18.4,0.,2.25]),origin=np.array([-20.,-20.,0.]),resolution=.5,region=0,
        lower=np.array([-18.,-18.,1.5]),upper=np.array([18.,18.,3.5]))
    assert result is not None and result[2]==3
    assert result[0][0]<16.5 and result[1][0]<16.5


def test_unknown_corridor_is_not_invented_by_transfer_search():
    safe=np.zeros((80,80),bool);safe[30:50,5:20]=True;heat=np.ones_like(safe,float)
    result=transfer_reference(safe,heat,np.zeros_like(safe,int),np.array([10.,0.,2.25]),
        origin=np.array([-20.,-20.,0.]),resolution=.5,region=0,
        lower=np.array([-18.,-18.,1.5]),upper=np.array([18.,18.,3.5]))
    assert result is None


def test_failure_memory_excludes_all_heights_and_headings_in_same_xy_neighborhood():
    _,_,ref,_,_,_=setup()
    ref.failure_centers[0,0,0]=torch.tensor([3.,0.,2.])
    ref.failure_until[0,0,0]=100
    xyz=torch.tensor([[[[[3.,0.,1.75],[3.,0.,3.25],[7.25,0.,2.25]]]]])
    allowed=ref._candidate_constraint(xyz,torch.tensor([0]),torch.tensor([0]))
    assert allowed.flatten().tolist()==[False,False,True]


def test_actual_prediction_outcome_is_unique_and_uses_measured_map_only():
    _,mapper,ref,_,_,_=setup()
    ref.promised_cells[0,0,:4]=torch.tensor([5,5,10,-1])
    mapper.seen_free_voxels.reshape(2,-1)[0,10]=False
    assert ref._realized()[0,0]==1
    mapper.seen_free_voxels.reshape(2,-1)[0,10]=True
    assert ref._realized()[0,0]==2


def test_boundary_observation_distinguishes_map_exterior_and_exposes_six_distances():
    _,mapper,ref,state,regions,steps=setup()
    state[...,0]=9.25
    scheduler=ResponsibilityScheduler(2,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    builder=VelocityObservationBuilder(mapper,scheduler,reference_mode=MODE_V2,viewpoint_reference=ref,
        local_shape_zyx=(4,8,8),flight_bounds=(ref.flight_lower,ref.flight_upper))
    obs,critic,_,_=builder.build(state,torch.ones(2,2,4,8,8),torch.zeros(2,2,4),steps)
    assert obs['ego'].shape[-1]==21 and obs['local_map'].shape[2]==6
    assert critic['agent_state'].shape[-1]==40
    assert (obs['ego'][...,-5]<0).all()  # Signed distance to +X control boundary.
    exterior=obs['local_map'][:,:,5]==0
    assert obs['local_map'][:,:,2][exterior].eq(1).all()
    assert not ((obs['local_map'][:,:,0]>0)&(obs['local_map'][:,:,2]>0)).any()


def test_transfer_reference_gets_motion_guidance_and_is_not_reindexed_by_support_region():
    _,mapper,ref,state,regions,steps=setup()
    ref.positions.copy_(state[...,:3]);ref.positions[:,0,0]+=3.;ref.positions[:,1,1]+=3.
    ref.kind.fill_(2);ref.valid.fill_(False)
    scheduler=ResponsibilityScheduler(2,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    scheduler.active_region.fill_(1)
    builder=VelocityObservationBuilder(mapper,scheduler,reference_mode=MODE_V2,viewpoint_reference=ref,
        local_shape_zyx=(4,6,6),flight_bounds=(ref.flight_lower,ref.flight_upper))
    obs,_,potential,_=builder.build(state,torch.ones(2,2,4,8,8),torch.zeros(2,2,4),steps)
    assert potential.reference_forward_gate.eq(1).all()
    torch.testing.assert_close(obs['task'][:,0,:2],torch.tensor([[3/75,0.],[3/75,0.]]))
    torch.testing.assert_close(obs['task'][:,1,:2],torch.tensor([[0.,3/75],[0.,3/75]]))


def test_inward_and_tangential_commands_are_not_penalized_at_boundary():
    position=torch.tensor([[8.4,0.,2.5]]).expand(3,-1)
    command=torch.tensor([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.]])
    cost=boundary_outward_cost(position,command,torch.tensor([-8.5,-8.5,1.5]),
        torch.tensor([8.5,8.5,3.5]),torch.tensor([2.,2.,.5]))
    assert cost[0]>0 and cost[1]==0 and cost[2]==0


def test_v2_independent_reset_clears_all_new_memories_and_preserves_other_world():
    _,mapper,ref,state,regions,steps=setup()
    ref.update(state,regions,steps)
    ref.failure_centers.fill_(2.);ref.failure_until.fill_(200)
    ref.destination.fill_(3.);ref.destination_valid.fill_(True);ref.promised_cells.fill_(17)
    fields={k:v[1].clone() for k,v in vars(ref).items() if isinstance(v,torch.Tensor) and v.shape[:2]==(2,2)}
    ref.reset_indices([0])
    assert not ref.failure_until[0].any() and not ref.destination_valid[0].any()
    assert ref.promised_cells[0].eq(-1).all()
    for k,v in fields.items():torch.testing.assert_close(getattr(ref,k)[1],v,rtol=0,atol=0)


def test_v2_assigns_real_views_and_retires_stalled_neighborhood_using_actual_outcome():
    _,mapper,ref,state,regions,steps=setup()
    mapper.state.fill_(-1);mapper.state[:,:,8:32,8:32]=0
    mapper.seen_free_voxels.copy_(mapper.state==0)
    assert ref.update(state,regions,steps)
    assert ref.valid.all() and ref.kind.eq(1).all()
    previous=ref.positions.clone()
    assert ref.update(state,regions,steps+90)
    assert ref.failed_assignments.eq(1).all()
    torch.testing.assert_close(ref.failure_centers[:,:,0],previous)
    assert (ref.failure_until[:,:,0]>90).all()
    for w,a in torch.nonzero(ref.valid,as_tuple=False).tolist():
        assert torch.linalg.vector_norm(ref.positions[w,a,:2]-previous[w,a,:2])>=ref.cfg['failure_radius_m']


def test_reaching_a_pose_without_actual_new_observation_cannot_reset_failure_clock_forever():
    _,mapper,ref,state,regions,steps=setup()
    mapper.state.fill_(-1);mapper.state[:,:,8:32,8:32]=0
    mapper.seen_free_voxels.copy_(mapper.state==0)
    ref.update(state,regions,steps)
    previous=ref.positions.clone()
    state[...,:3]=ref.positions
    state[...,3]=torch.cos(ref.yaws/2);state[...,6]=torch.sin(ref.yaws/2)
    assert ref.update(state,regions,steps+30)
    assert ref.failed_assignments.eq(1).all()
    torch.testing.assert_close(ref.failure_centers[:,:,0],previous)
    assert ref.realized_gain.eq(0).all()


def test_fresh1600_configuration_and_old_checkpoint_incompatibility_are_explicit():
    cfg,_,_,_,_,_=setup()
    assert cfg['timing']['episode_steps']==16000 and cfg['timing']['episode_seconds']==1600
    assert cfg['training']['total_agent_transitions']==700*48*2*256
    assert cfg['ppo']['update_epochs']==4 and cfg['training']['evaluation_interval_updates']==30
    old=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_viewpose1500_v2.yaml')
    with pytest.raises(ValueError,match='reference mode differs'):require_reference_compatibility(old,cfg)
    broken=deepcopy(cfg);broken['observation']['ego_dim']=15
    with pytest.raises(ValueError,match='ego_dim'):validate_velocity_exploration_config(broken)
