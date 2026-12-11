import numpy as np
import torch

from test_frontier_transfer_boundary_v2 import setup as setup_v2
from racer_rmappo.observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3,MODE_V3
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.gpu_exploration_map import ResponsibilityScheduler
from racer_rmappo.velocity_ppo import clip_network_gradients,value_fit_statistics
from racer_rmappo.frontier_transfer_reference import transfer_reference
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,validate_velocity_exploration_config
from racer_rmappo.velocity_reference import require_reference_compatibility
from pathlib import Path
from copy import deepcopy
import pytest


def setup():
    cfg,mapper,old,state,regions,steps=setup_v2()
    ref=ObservedViewpointReferenceV3(mapper,cfg['vehicle'],settings=cfg['mapping']['viewpoint_reference'],
        flight_bounds=(old.flight_lower,old.flight_upper))
    return cfg,mapper,ref,state,regions,steps


def seed_transfer(ref,state,regions):
    ref.initialized.fill_(True);ref.regions.copy_(regions);ref.kind.fill_(2)
    ref.positions.copy_(state[...,:3]);ref.positions[...,0]+=2.
    ref.destination.copy_(state[...,:3]);ref.destination[...,0]+=6.
    ref.destination_valid.fill_(True);ref.best_distance.fill_(2.)
    ref.destination_best_route_m.fill_(20.)


def test_stalled_global_job_expires_independently_of_local_waypoint_progress():
    _,_,ref,state,regions,_=setup();seed_transfer(ref,state,regions)
    ref.progress_steps.fill_(300)  # Current local waypoint may still be improving.
    previous=ref.destination.clone()
    forced,failed=ref._prepare_destination(state,regions,torch.full((2,2),310),torch.tensor([True,False]))
    assert forced[0].all() and failed[0].all() and not forced[1].any()
    assert not ref.destination_valid[0].any() and ref.destination_valid[1].all()
    torch.testing.assert_close(ref.destination_cold_centers[0,:,0],previous[0])
    assert ref.destination_retire_reason[0].eq(1).all()


def test_repeated_route_failures_retire_destination_without_poisoning_local_views():
    _,_,ref,state,regions,_=setup();seed_transfer(ref,state,regions)
    w=torch.tensor([0]);a=torch.tensor([0]);time=torch.zeros(2,2,dtype=torch.long)
    destination=ref.destination[0,0].clone()
    for i in range(3):time.fill_(i*90);ref._record_failure(w,a,time)
    assert ref.failed_assignments[0,0]==3 and not ref.destination_valid[0,0]
    assert not ref.failure_until.any()  # Motion failure does not blacklist view patches.
    torch.testing.assert_close(ref.destination_cold_centers[0,0,0],destination)
    assert ref.destination_retire_reason[0,0]==3
    assert len(ref._transfer_target_exclusions(0,0))==1


def test_productive_local_view_interrupts_an_unfinished_remote_transfer():
    _,mapper,ref,state,regions,steps=setup()
    mapper.state.fill_(-1);mapper.state[:,:,8:32,8:32]=0
    mapper.seen_free_voxels.copy_(mapper.state==0)
    seed_transfer(ref,state,regions)
    assert ref.update(state,regions,steps+90)
    assert ref.valid.all() and ref.kind.eq(1).all()
    assert not ref.destination_valid.any()
    assert (ref.expected_gain>=2).all()


def test_remaining_route_progress_allows_detours_and_never_resets_on_oscillation():
    _,_,ref,_,_,_=setup();goal=np.array([6.,0.,2.25]);point=np.array([2.,0.,2.25])
    ref._accept_route_result(0,0,(point,goal,2,{'remaining_route_m':100.}))
    ref.destination[0,0]=torch.tensor(goal);ref.destination_valid[0,0]=True
    ref.current_steps[0,0]=100
    ref._accept_route_result(0,0,(point,goal,2,{'remaining_route_m':110.}))
    ref._accept_route_result(0,0,(point,goal,2,{'remaining_route_m':99.5}))
    assert ref.destination_progress_step[0,0]==0
    ref._accept_route_result(0,0,(point,goal,2,{'remaining_route_m':98.}))
    assert ref.destination_progress_step[0,0]==100
    ref.current_steps[0,0]=200
    ref._accept_route_result(0,0,(point,goal,2,{'remaining_route_m':99.}))
    assert ref.destination_progress_step[0,0]==100


def test_transfer_waypoints_have_passage_tolerance_but_observation_pose_still_precise():
    _,_,ref,_,_,_=setup();ref.kind[0]=torch.tensor([2,1])
    reached=ref._reached(torch.ones(2,2));held=ref._held(torch.ones(2,2))
    assert reached[0].tolist()==[True,False] and held[0].tolist()==[True,False]


def test_destination_arrival_cools_target_without_reporting_failure():
    _,_,ref,state,regions,_=setup();seed_transfer(ref,state,regions)
    ref.destination.copy_(state[...,:3])
    forced,failed=ref._prepare_destination(state,regions,torch.full((2,2),20),None)
    assert forced.all() and not failed.any() and ref.destination_retire_reason.eq(4).all()
    assert ref.destination_cold_until[:,:,0].eq(20+300).all()
    assert not ref.destination_cold_until[:,:,1:].any()


def test_new_reset_memories_preserve_other_world_and_restore_infinite_route_baseline():
    _,_,ref,state,regions,_=setup();seed_transfer(ref,state,regions)
    ref.destination_cold_until.fill_(1000);ref.destination_retired.fill_(4)
    before={k:v[1].clone() for k,v in vars(ref).items() if isinstance(v,torch.Tensor) and v.shape[:2]==(2,2)}
    ref.reset_indices([0])
    assert not ref.destination_cold_until[0].any() and not ref.destination_retired[0].any()
    assert ref.destination_best_route_m[0].isinf().all()
    for name,value in before.items():torch.testing.assert_close(getattr(ref,name)[1],value,rtol=0,atol=0)


def test_critic_distance_is_normalized_and_global_xy_position_is_explicit():
    _,mapper,ref,state,_,steps=setup();state[:,0,0]=7.;state[:,1,0]=-7.
    scheduler=ResponsibilityScheduler(2,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    builder=VelocityObservationBuilder(mapper,scheduler,reference_mode=MODE_V3,viewpoint_reference=ref,
        local_shape_zyx=(4,6,6),flight_bounds=(ref.flight_lower,ref.flight_upper),
        critic_agent_state_dim=40,critic_state_version='normalized_position_v2')
    obs,critic,_,_=builder.build(state,torch.ones(2,2,4,8,8),torch.zeros(2,2,4),steps)
    values=critic['agent_state'];assert values.shape==(2,2,40)
    gap=torch.linalg.vector_norm(state[:,0,:3]-state[:,1,:3],dim=-1)
    torch.testing.assert_close(values[:,:,33],(gap/torch.linalg.vector_norm(mapper.size_xyz))[:,None].expand(-1,2))
    torch.testing.assert_close(values[:,:,34:36],state[...,:2]/10.)
    assert values[:,:,36:].eq(0).all() and obs['ego'].shape[-1]==21


def test_separate_clipping_keeps_actor_step_independent_of_critic_gradient_size():
    clipped=[]
    for size in [1.,10000.]:
        actor=torch.nn.Parameter(torch.zeros(2));critic=torch.nn.Parameter(torch.zeros(2))
        actor.grad=torch.tensor([3.,4.]);critic.grad=torch.tensor([size,0.])
        diagnostic=clip_network_gradients([actor],[critic],.5,'separate_actor_critic')
        clipped.append(actor.grad.clone())
        assert actor.grad.norm()<=.500001 and critic.grad.norm()<=.500001 and diagnostic['shared']==0
    torch.testing.assert_close(*clipped,rtol=0,atol=0)


def test_explained_variance_reports_perfect_wrong_and_constant_targets():
    target=torch.tensor([1.,2.,3.])
    assert value_fit_statistics(target,target)['optimization/explained_variance_before_update']==1.
    assert value_fit_statistics(-target,target)['optimization/explained_variance_before_update']==-3.
    assert value_fit_statistics(target,torch.ones(3))['optimization/explained_variance_defined']==0.


def test_route_metadata_measures_connected_path_and_cold_targets_stay_traversable():
    safe=np.ones((80,80),bool);safe[:,40]=False;safe[8:18,40]=True
    heat=np.zeros_like(safe,float);heat[35:45,65:75]=2.
    args=dict(origin=np.array([-20.,-20.,0.]),resolution=.5,region=0,lower=np.array([-18.,-18.,1.5]),
        upper=np.array([18.,18.,3.5]),minimum_range_m=12.,return_details=True)
    start=np.array([-10.,0.,2.25]);waypoint,goal,kind,meta=transfer_reference(safe,heat,np.zeros_like(safe,int),start,**args)
    assert meta['remaining_route_m']>np.linalg.norm(goal-start)+5.
    result=transfer_reference(safe,heat,np.zeros_like(safe,int),start,
        target_exclusions=[(waypoint,3.)],**args)
    assert result is not None and result[2]==2


def test_fresh1900_contract_requires_new_critic_semantics_and_rejects_old_reference():
    root=Path(__file__).resolve().parents[2]
    cfg=load_velocity_exploration_config(root/'configs/exploration_velocity_two_agent_fresh700_loop1900.yaml')
    assert cfg['timing']['episode_steps']==19000 and cfg['timing']['policy_clock_steps']==19000
    assert cfg['training']['total_agent_transitions']==700*48*2*256
    assert cfg['ppo']['gradient_clip_mode']=='separate_actor_critic'
    old=load_velocity_exploration_config(root/'configs/exploration_velocity_two_agent_fresh700_frontier1750.yaml')
    with pytest.raises(ValueError,match='reference mode differs'):require_reference_compatibility(old,cfg)
    wrong=deepcopy(cfg);wrong['observation']['critic_state_version']='legacy_v1'
    with pytest.raises(ValueError,match='normalized critic'):validate_velocity_exploration_config(wrong)
