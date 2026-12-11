from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from racer_rmappo.large_patch_cleanup import LargePatchCleanup,cleanup_settings,label_large_patches
from racer_rmappo.coverage_completion import CoverageCompletion
from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,validate_velocity_exploration_config
from racer_rmappo.velocity_reference import require_reference_compatibility
from test_velocity_loop_recovery_v3 import setup as reference_setup

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/exploration_velocity_two_agent_fresh700_patch1900.yaml'


def setup(device='cpu'):
    cfg,mapper,ref,state,regions,steps=reference_setup()
    if device!='cpu':
        # Build a real CUDA mapper rather than moving isolated task outputs.
        from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap
        mapper=GpuObservedSwarmMap(2,2,mapper.camera,size_m=(20.,20.,5.),responsibility_layout='radial_sectors',
            responsibility_regions=2,responsibility_grid=(1,2),responsibility_reference_radius_m=6.,device=device)
        from racer_rmappo.observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3
        ref=ObservedViewpointReferenceV3(mapper,cfg['vehicle'],settings=cfg['mapping']['viewpoint_reference'],
            flight_bounds=(ref.flight_lower,ref.flight_upper))
        state=state.to(device);steps=steps.to(device);regions=regions.to(device)
    mapper.state.fill_(0)
    mapper.state[:,:,4:16,4:16]=-1;mapper.state[:,:,24:36,24:36]=-1
    mapper.seen_free_voxels.copy_(mapper.state==0)
    settings=load_velocity_exploration_config(CONFIG)['mapping']['large_patch_cleanup']
    cleanup=LargePatchCleanup(mapper,settings)
    ref.cleanup=cleanup
    return mapper,cleanup,ref,state,regions,steps


def test_two_thick_patches_are_distinct_jobs_with_unique_owners_and_height_bounds():
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps)
    assert jobs.task_count.tolist()==[2,2]
    assert jobs.active.all() and all(len(set(row))==2 for row in jobs.assignment.tolist())
    torch.testing.assert_close(jobs.areas[:,:2],torch.full((2,2),36.))
    torch.testing.assert_close(jobs.volumes[:,:2],torch.full((2,2),180.))
    assert jobs.bounds[:,:2,2].eq(0).all() and jobs.bounds[:,:2,5].eq(5).all()


@pytest.mark.parametrize('layers',[1,2,3])
def test_large_but_thin_height_layer_gaps_never_become_jobs(layers):
    mapper,jobs,_,state,_,steps=setup();mapper.state.fill_(0);mapper.state[:,:layers]=-1
    jobs.update(state,steps)
    assert jobs.task_count.eq(0).all() and not jobs.active.any()


def test_tiny_holes_are_ignored_and_a_thin_sheet_cannot_join_large_patches():
    mapper,jobs,_,state,_,steps=setup();mapper.state[:,:,20:22,20:22]=-1
    jobs.cfg['start_known_fraction']=.7
    mapper.state[:,0]=-1  # full-map .5m sheet joins everything in raw 3-D unknown CCs
    jobs.update(state,steps)
    assert jobs.task_count.eq(2).all()
    assert jobs.labels[:,5,5].eq(-1).all()


def test_late_trigger_uses_observed_map_only_and_does_not_activate_in_early_exploration():
    mapper,jobs,_,state,_,steps=setup();mapper.state[:,:,:20]=-1
    jobs.update(state,steps)
    assert jobs.known_fraction.lt(.8).all() and not jobs.active.any()


def test_task_identity_survives_component_relabeling_and_volume_progress_refreshes_clock():
    mapper,jobs,_,state,_,steps=setup();jobs.cfg['start_known_fraction']=.7;jobs.update(state,steps)
    old=jobs.assignment.clone();started=jobs.started.clone()
    # Remove a full coarse column from the left patch; still > min area? Enlarge
    # the right patch instead so its mass sort order changes without moving jobs.
    mapper.state[:,:,24:36,20:24]=-1
    jobs.note_route(0,0,20.,50);jobs.note_route(1,0,20.,50)
    jobs.update(state,steps+100)
    assert jobs.active.all() and torch.equal(jobs.started,started)
    assert not torch.equal(jobs.assignment,old)
    assert jobs.changed.all()  # uncleared initial assignment change flags


def test_actual_patch_reduction_refreshes_progress_and_disappearing_patch_retires():
    mapper,jobs,_,state,_,steps=setup();jobs.cfg['minimum_area_m2']=20.;jobs.cfg['minimum_volume_m3']=30.
    jobs.update(state,steps);a=int(torch.nonzero(jobs.assignment[0]==0)[0])
    mapper.state[:,:,4:8,4:16]=0
    jobs.update(state,steps+100)
    assert jobs.progress_steps[0,a]==100
    mapper.state[:,:,4:16,4:16]=0;jobs.update(state,steps+200)
    assert jobs.retired[0,a]>=1 and jobs.finish_reason[0,a]==1


def test_route_progress_cannot_be_refreshed_by_oscillation_and_stale_jobs_cool_per_agent():
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps)
    jobs.note_route(0,0,20.,10);jobs.note_route(0,0,19.5,100)
    assert jobs.progress_steps[0,0]==10
    jobs.note_route(0,0,18.,200);jobs.note_route(0,0,19.,300)
    assert jobs.progress_steps[0,0]==200
    box=jobs.job_bounds[0,0].clone();jobs.retire(0,0,300,2)
    assert jobs._cold(0,0,box,300) and not jobs._cold(0,1,box,300)
    assert not jobs._cold(0,0,box,2101)


def test_stagnation_and_total_job_deadline_are_independent_of_reference_switches():
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps)
    jobs.update(state,steps+450)
    assert jobs.retired.ge(1).all() and jobs.finish_reason.eq(2).all()
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps)
    jobs.progress_steps.fill_(2999);jobs.update(state,steps+3000)
    assert jobs.retired.ge(1).all() and jobs.finish_reason.eq(2).all()


def test_gain_targets_the_owned_patch_and_can_cross_original_responsibility_boundary():
    _,jobs,ref,state,regions,steps=setup();jobs.update(state,steps)
    # Same camera pose sees the left patch; only its owner may claim its novelty.
    agent=int(torch.nonzero(jobs.assignment[0]==0)[0]);other=1-agent
    pos=torch.tensor([[-1.,-5.,2.25],[-1.,-5.,2.25]])
    yaw=torch.full((2,),np.pi);world=torch.zeros(2,dtype=torch.long)
    gain=ref.gain(pos,yaw,world,torch.full((2,),1),agents=torch.tensor([agent,other]))
    assert gain[0]>0 and gain[1]==0


def test_real_reference_update_selects_safe_task_facing_views():
    mapper,jobs,ref,state,regions,steps=setup();jobs.update(state,steps)
    assert ref.update(state,regions,steps)
    assert ref.valid.all()
    assert ref.expected_gain.ge(2).all()
    world=torch.arange(2)[:,None].expand(2,2).flatten();agent=torch.arange(2)[None].expand(2,2).flatten()
    keys=ref.promised_cells.flatten(0,1)
    assert ((keys<0)|jobs.allow_unknown(world,keys.clamp_min(0),agent)).all()
    assert ((ref.positions>=ref.reference_lower)&(ref.positions<=ref.reference_upper)).all()


def test_productive_long_patch_transfer_uses_job_budget_instead_of_old_120_second_limit():
    _,jobs,ref,state,regions,steps=setup();jobs.update(state,steps);jobs.changed.zero_()
    from test_velocity_loop_recovery_v3 import seed_transfer
    seed_transfer(ref,state,regions);ref.destination_progress_step.fill_(1400)
    forced,failed=ref._prepare_destination(state,regions,torch.full_like(ref.current_steps,1500),None)
    assert not forced.any() and not failed.any() and ref.destination_valid.all()


def test_no_connected_patch_reference_retires_job_without_inventing_unknown_transit():
    mapper,jobs,ref,state,regions,steps=setup();jobs.update(state,steps)
    mapper.state[:,:,:,20]=1  # observed wall separates positive-X vehicle from left patch
    left=int(jobs.labels[0,1,1]);jobs.assignment[0,0]=left
    jobs.job_bounds[0,0]=jobs.bounds[0,left]
    result=ref._transfer_references(state,torch.tensor([0]),torch.tensor([0]),regions[0,:1])
    assert result==[None] and not jobs.active[0,0] and jobs.finish_reason[0,0]==3
    assert jobs.cold_until[0,0].gt(0).any() and not jobs.cold_until[0,1].any()


def test_selective_reset_preserves_every_other_world_tensor_and_all_cleanup_memory():
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps);jobs.retire(0,0,100,2)
    before={k:v[1].clone() for k,v in vars(jobs).items() if isinstance(v,torch.Tensor)}
    jobs.reset_indices([0])
    assert not jobs.active[0].any() and jobs.labels[0].eq(-1).all() and not jobs.cold_until[0].any()
    for name,value in before.items():torch.testing.assert_close(getattr(jobs,name)[1],value,rtol=0,atol=0)


def test_world_mask_prevents_other_world_task_changes():
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps,world_mask=torch.tensor([True,False]))
    assert jobs.active[0].all() and not jobs.active[1].any() and jobs.last_refresh[1]==-100000


def test_pause_fingerprint_includes_patch_assignments_and_cooldowns(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    _,jobs,_,state,_,steps=setup();jobs.update(state,steps)
    backend=SimpleNamespace(patch_cleanup=jobs,probe=SimpleNamespace(controller=None,
        state=lambda **kw:state,timing=SimpleNamespace(snapshot=lambda:(1,.1))))
    before=pause_fingerprint(backend,());jobs.retire(0,0,100,2)
    assert before['patch_cleanup']!=pause_fingerprint(backend,())['patch_cleanup']


def tracker():
    return CoverageCompletion(1,.9,dict(mode='bounded_cleanup',cleanup_seconds=120.,
        stagnation_seconds=30.,progress_fraction=.0001,task_aware=True,task_cleanup_seconds=300.))


def advance(t,time,*,active=True,coverage=.91,healthy=True,deadline=False):
    return t.advance(torch.tensor([coverage]),torch.tensor([float(time)]),torch.tensor([healthy]),
        torch.tensor([deadline]),cleanup_active=torch.tensor([active]))


def test_active_patch_transfer_gets_time_after_90_but_never_exceeds_hard_cleanup_limit():
    t=tracker();advance(t,100)
    for time in (130,220,399):assert not advance(t,time)['success'].item()
    result=advance(t,400);assert result['success'].item() and result['finish_code'].item()==2


def test_ordinary_completion_when_no_patch_and_crash_deadline_full_coverage_override_jobs():
    t=tracker();advance(t,100,active=False)
    assert advance(t,130,active=False)['finish_code'].item()==3
    for kwargs,success,code in ((dict(healthy=False,coverage=1.),False,0),
        (dict(deadline=True),True,4),(dict(coverage=1.),True,1),
        (dict(deadline=True,coverage=.89),False,0)):
        t=tracker();advance(t,100);result=advance(t,110,**kwargs)
        assert result['success'].item()==success and result['finish_code'].item()==code


def test_new_config_resets_jobs_requires_task_state_and_rejects_implicit_old_checkpoint_transfer():
    cfg=load_velocity_exploration_config(CONFIG)
    assert cfg['timing']['episode_seconds']==1900 and cfg['training']['curriculum_enabled'] is False
    old=deepcopy(cfg);old['mapping'].pop('large_patch_cleanup')
    with pytest.raises(ValueError,match='reference mode differs'):require_reference_compatibility(old,cfg)
    wrong=deepcopy(cfg);wrong['completion']['task_aware']=False
    with pytest.raises(ValueError,match='task-aware'):validate_velocity_exploration_config(wrong)
    wrong=deepcopy(cfg);wrong['completion']['mode']='immediate'
    with pytest.raises(ValueError,match='task-aware'):validate_velocity_exploration_config(wrong)
    wrong=deepcopy(cfg);wrong['reset']['cleared_state'].remove('large_patch_cleanup')
    with pytest.raises(ValueError,match='cleared_state'):validate_velocity_exploration_config(wrong)
    with pytest.raises(ValueError,match='cleanup state'):
        tracker().advance(torch.tensor([.9]),torch.tensor([0.]),torch.tensor([True]),torch.tensor([False]))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='native GPU check is run separately when available')
def test_cuda_map_reductions_assignment_and_voxel_scoping_match_cpu():
    _,cpu,_,state,_,steps=setup();cpu.update(state,steps)
    _,gpu,ref,state,regions,steps=setup('cuda:0');gpu.update(state,steps)
    for name in ('labels','bounds','volumes','areas','assignment','region'):
        torch.testing.assert_close(getattr(gpu,name).cpu(),getattr(cpu,name))
    assert ref.update(state,regions,steps) and ref.valid.all() and ref.expected_gain.ge(2).all()
    world=torch.arange(2,device=gpu.device)[:,None].expand(2,2).flatten()
    agents=torch.arange(2,device=gpu.device)[None].expand(2,2).flatten();keys=ref.promised_cells.flatten(0,1)
    assert ((keys<0)|gpu.allow_unknown(world,keys.clamp_min(0),agents)).all()
