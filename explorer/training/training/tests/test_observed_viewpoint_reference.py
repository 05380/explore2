from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, ResponsibilityScheduler
from racer_rmappo.observed_viewpoint_reference import ObservedViewpointReference, MODE
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,validate_velocity_exploration_config
from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
from racer_rmappo.velocity_reference import require_reference_compatibility

ROOT=Path(__file__).resolve().parents[2]


def setup():
    cfg=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_viewpose1500.yaml')
    camera=dict(width=32,height=24,fx=28.,fy=28.,cx=15.5,cy=11.5,
        forward_axis_body=[1.,0.,0.],up_axis_body=[0.,0.,1.],
        mount_position_body_m=[.25,0.,0.],min_depth_m=.2,max_depth_m=10.)
    mapper=GpuObservedSwarmMap(2,2,camera,size_m=(20.,20.,5.),responsibility_layout='radial_sectors',
        responsibility_regions=2,responsibility_grid=(1,2),responsibility_reference_radius_m=6.,device='cpu')
    mapper.state[:,:,8:32,8:32]=0
    mapper.seen_free_voxels.copy_(mapper.state==0)
    reference=ObservedViewpointReference(mapper,cfg['vehicle'],settings=cfg['mapping']['viewpoint_reference'])
    state=torch.zeros(2,2,13);state[...,3]=1.;state[...,2]=2.25
    state[:,0,0]=1.;state[:,0,1]=-2.;state[:,1,0]=-1.;state[:,1,1]=2.
    regions=torch.tensor([[0,1],[0,1]]);steps=torch.zeros(2,dtype=torch.long)
    return cfg,mapper,reference,state,regions,steps


def test_candidates_are_real_free_safe_views_with_nonzero_occlusion_limited_gain():
    _,mapper,reference,state,regions,steps=setup()
    assert reference.update(state,regions,steps)
    assert reference.valid.all(),reference.valid
    w=torch.arange(2)[:,None].expand(2,2).flatten();a=torch.arange(2)[None].expand(2,2).flatten()
    assert reference._geometry_safe(reference.positions.flatten(0,1),state,w,a).all()
    assert (reference.expected_gain>=2).all()
    assert (reference.positions-state[...,:3]).abs().max()>1.
    _,_,indices=reference._gather(mapper.state,torch.arange(2),reference.positions)
    assert (mapper.region_ids.flatten()[indices]==regions).all()


def test_occluded_unknown_and_outside_volume_never_count_as_visible_gain():
    _,mapper,reference,state,regions,steps=setup()
    mapper.state.fill_(0);mapper.seen_free_voxels.fill_(True)
    mapper.state[:,:,:,24:]=-1;mapper.seen_free_voxels[:,:,:,24:]=False
    mapper.state[:,:,:,23]=1
    pos=torch.tensor([[.25,.25,2.25],[.25,.25,2.25]])
    gain=reference.gain(pos,torch.zeros(2),torch.arange(2),torch.zeros(2,dtype=torch.long))
    assert not gain.any()
    mapper.state[:,:,:,23]=0
    gain=reference.gain(pos,torch.zeros(2),torch.arange(2),torch.zeros(2,dtype=torch.long))
    assert (gain>0).all() and (gain<=len(reference.rays)).all()
    mapper.state.fill_(0);mapper.seen_free_voxels.fill_(True)
    assert not reference.gain(pos,torch.zeros(2),torch.arange(2),torch.zeros(2,dtype=torch.long)).any()


def test_goal_holds_and_new_obstacle_invalidates_it_before_minimum_hold():
    _,mapper,reference,state,regions,steps=setup()
    reference.update(state,regions,steps);old=reference.positions.clone();generation=reference.generation.clone()
    assert not reference.update(state,regions,steps+10)
    torch.testing.assert_close(reference.positions,old,rtol=0,atol=0)
    for w in range(2):
        for a in range(2):
            xyz=torch.floor((old[w,a]-mapper.origin_xyz)/mapper.resolution).long()
            mapper.state[w,xyz[2],xyz[1],xyz[0]]=1
    assert reference.update(state,regions,steps+10)
    assert (reference.generation>generation).all()
    assert not (reference.positions==old).all(-1).any()


def test_stagnation_retires_goal_and_cools_its_pose_yaw_key():
    _,mapper,reference,state,regions,steps=setup()
    reference.update(state,regions,steps)
    key=reference._key(reference.positions,reference.yaws).clone()
    assert reference.update(state,regions,steps+90)
    assert (reference.cooldown_keys==key[:,:,None]).any(-1).all()
    assert (reference.cooldown_until.max(-1).values>90).all()
    assert not (reference._key(reference.positions,reference.yaws)==key).any()


def test_unknown_only_map_returns_scan_reference_without_inventing_free_space():
    _,mapper,reference,state,regions,steps=setup()
    mapper.state.fill_(-1);before=mapper.state.clone()
    assert reference.update(state,regions,steps)
    assert not reference.valid.any()
    torch.testing.assert_close(reference.positions,state[...,:3])
    assert reference.yaws.abs().min()>1.
    torch.testing.assert_close(mapper.state,before,rtol=0,atol=0)


def test_selective_reset_and_update_preserve_other_world_goal_and_cooldown():
    _,mapper,reference,state,regions,steps=setup()
    reference.update(state,regions,steps)
    fields=[k for k,v in vars(reference).items() if isinstance(v,torch.Tensor) and v.shape[:2]==(2,2)]
    before={k:getattr(reference,k)[1].clone() for k in fields}
    reference.reset_indices([0]);mapper.reset_indices([0])
    reference.update(state,regions,steps,world_mask=torch.tensor([True,False]))
    for key,value in before.items():torch.testing.assert_close(getattr(reference,key)[1],value,rtol=0,atol=0)
    assert not reference.valid[0].any() and reference.valid[1].all()


def test_pose_approach_and_independent_observation_yaw_allow_stationary_observation():
    _,mapper,reference,state,regions,steps=setup()
    reference.positions.copy_(state[...,:3]);reference.positions[...,0]+=3.
    reference.yaws.fill_(torch.pi/2);reference.valid.fill_(True)
    scheduler=ResponsibilityScheduler(2,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    builder=VelocityObservationBuilder(mapper,scheduler,reference_mode=MODE,viewpoint_reference=reference,
                                       local_shape_zyx=(4,6,6))
    depth=torch.ones(2,2,4,8,8);action=torch.zeros(2,2,4)
    obs,_,potential,_=builder.build(state,depth,action,steps)
    torch.testing.assert_close(potential.reference_yaw_error_rad,torch.zeros(2,2))
    assert potential.reference_forward_gate.min()==1.
    state[...,:3]=reference.positions
    obs,_,potential,_=builder.build(state,depth,action,steps)
    torch.testing.assert_close(potential.reference_yaw_error_rad,torch.full((2,2),torch.pi/2))
    assert not potential.reference_forward_gate.any()
    assert obs['task'].shape[-1]==12


def test_reference_memory_is_in_pause_fingerprint(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    _,_,reference,state,regions,steps=setup()
    reference.update(state,regions,steps)
    backend=SimpleNamespace(viewpoint_reference=reference,probe=SimpleNamespace(controller=None,
        state=lambda **kwargs:state,timing=SimpleNamespace(snapshot=lambda:(1,.1,1,1))))
    before=pause_fingerprint(backend,())
    reference.cooldown_until[0,0,0]=100
    assert before['viewpoint_reference']!=pause_fingerprint(backend,())['viewpoint_reference']


def test_new_config_and_checkpoint_reference_contract_reject_missing_reset_or_changed_settings():
    cfg=load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_viewpose1500.yaml')
    assert cfg['scenario']['agents_per_world']==2 and cfg['timing']['episode_seconds']==1500
    assert cfg['training']['total_agent_transitions']==700*48*2*256
    assert cfg['reward']['information_gain_coverage_ramp']['max_multiplier']==3.
    other=deepcopy(cfg);other['mapping']['viewpoint_reference']['planning_radius_m']=10.
    with pytest.raises(ValueError,match='reference mode differs'):
        require_reference_compatibility(cfg,other)
    other=deepcopy(cfg);other['reset']['cleared_state'].remove('viewpoint_reference')
    with pytest.raises(ValueError,match='cleared_state'):
        validate_velocity_exploration_config(other)
