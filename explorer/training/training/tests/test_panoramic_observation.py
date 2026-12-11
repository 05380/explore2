from dataclasses import replace
import itertools
import math
import numpy as np
import pytest
from test_exploration_mission import setup
from racer_rmappo.exploration_mapping import FREE,UNKNOWN
from racer_rmappo.exploration_planning import clearance_mask,astar
from racer_rmappo.panoramic_observation import augment_panorama_views,boundary_position_indices


def test_boundary_sampling_keeps_both_heights_and_all_corners():
    points=np.array(list(itertools.product(range(4),range(4),range(2))))+.25
    chosen=boundary_position_indices(points,8)
    assert {tuple(points[i]) for i in chosen}==set(itertools.product((.25,3.25),(.25,3.25),(.25,1.25)))
    np.testing.assert_array_equal(chosen,boundary_position_indices(points+(50,-40,8),8))


def test_panorama_budget_is_balanced_safe_frozen_and_preserves_ordinary():
    snap,camera,_,old=setup();batch=replace(old,slots=old.slots+(None,)*61)
    snap.state[:]=UNKNOWN
    snap.state[5:15,5:15,1:11]=FREE
    safe=clearance_mask(snap,.5);before=snap.state.copy()
    result,features,audit=augment_panorama_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,clearance_mode='cube')
    assert len(result.slots)==64 and result.action_mask[-2:]==batch.action_mask[-2:]
    assert audit['ordinary_views']>0 and audit['sampled_positions']==8
    assert audit['generated_views']<=56
    counts=audit['selected_views_per_position'];assert max(counts)-min(counts)<=1
    assert all(any(p==original for p in result.slots) for original in old.slots if original is not None)
    assert len({p.candidate_id for p in result.slots if p})==sum(p is not None for p in result.slots)
    for p in result.slots:
        if p is None:continue
        assert astar(snap,(0,0,2.5),p.position_m,.5,safe=safe).status=='OK'
        assert p.candidate_id in features
    with pytest.raises(ValueError,match='stale'):result.resolve(0,batch.batch_id)
    np.testing.assert_array_equal(snap.state,before)
    repeat,_,_=augment_panorama_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,clearance_mode='cube')
    assert repeat==result


def test_panorama_rejects_stale_or_unbounded_inputs_and_handles_no_support():
    snap,camera,_,old=setup();batch=replace(old,slots=old.slots+(None,)*29);safe=clearance_mask(snap,.5)
    with pytest.raises(ValueError,match='identity'):
        augment_panorama_views(replace(snap,revision=99),batch,(0,0,2.5),camera,safe,.5,[],0.,max_views=24)
    with pytest.raises(ValueError,match='budget'):
        augment_panorama_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,max_views=32)
    with pytest.raises(ValueError,match='inside'):
        augment_panorama_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,max_views=24,subvoxel_offset_fraction=.5)
    snap.state[:]=FREE
    result,features,audit=augment_panorama_views(snap,batch,(0,0,2.5),camera,clearance_mask(snap,.5),.5,[],0.,max_views=24)
    assert result is batch and not features and audit['unknown_support_cells']==0


def test_fixed_sequence_diagnostic_cannot_insert_or_override_actions():
    from types import SimpleNamespace
    from racer_rmappo.candidate_sequence_diagnostic import select_sequence_action
    snap,camera,_,batch=setup()
    observation=SimpleNamespace(batch=batch,tensors={'action_mask':np.array(batch.action_mask)})
    request=dict(position_m=batch.slots[0].position_m,yaw_rad=batch.slots[0].yaw_rad)
    assert select_sequence_action(observation,request)==0
    request['yaw_rad']=1.
    with pytest.raises(ValueError,match='absent'):select_sequence_action(observation,request)
    request['match']='position';assert select_sequence_action(observation,request)==0
    observation.tensors['action_mask'][0]=False
    assert select_sequence_action(observation,request)==1
    request['position_m']=(100.,0.,2.5)
    with pytest.raises(ValueError,match='absent'):select_sequence_action(observation,request)
    observation.tensors['action_mask'][-2]=True
    assert select_sequence_action(observation,request)==batch.continue_index
