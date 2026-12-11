from dataclasses import replace
import numpy as np
import pytest
from test_exploration_mission import setup
from racer_rmappo.exploration_mapping import FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,astar,CandidateBatch
from racer_rmappo.active_observation import missing_clearance_support,augment_clearance_views,first_unknown_cells


def test_gap_views_use_same_safe_graph_and_do_not_fill_unknown():
    snap,camera,_,old=setup()
    batch=CandidateBatch('before',snap.episode_id,snap.revision,old.slots+(None,)*29,True)
    safe=clearance_mask(snap,.5)
    before=snap.state.copy()
    result,features,audit=augment_clearance_views(snap,batch,(0.,0.,2.5),camera,safe,.5,[],0.,max_views=8)
    assert audit['generated_views']>0 and audit['unknown_support_cells']>0
    assert len(result.slots)==32 and result.action_mask[-2:]==(True,True)
    assert result.batch_id!=batch.batch_id
    with pytest.raises(ValueError,match='stale'):
        result.resolve(0,batch.batch_id)
    for pose in result.slots:
        if pose is not None and pose.source=='clearance_view':
            assert safe[snap.spec.index(pose.position_m)]
            assert astar(snap,(0.,0.,2.5),pose.position_m,.5).status=='OK'
            assert features[pose.candidate_id]['clearance_support_score']>0
    np.testing.assert_array_equal(snap.state,before)


def test_obstacle_blocks_virtual_gain_and_is_not_a_missing_free_cell():
    snap,camera,_,batch=setup()
    assert first_unknown_cells(snap,batch.slots[0],camera)
    snap.state[14,:,:]=OCCUPIED
    assert not first_unknown_cells(snap,batch.slots[0],camera)
    safe=clearance_mask(snap,.5)
    weights,_,_,_=missing_clearance_support(snap,safe,(0,0,2.5),.5)
    assert not weights


def test_stale_batch_rejected_and_no_support_leaves_batch_unchanged():
    snap,camera,_,batch=setup()
    batch=replace(batch,slots=batch.slots+(None,)*29)
    with pytest.raises(ValueError,match='identity'):
        augment_clearance_views(replace(snap,revision=2),batch,(0,0,2.5),camera,clearance_mask(snap,.5),.5,[],0.)
    snap.state[:]=FREE
    result,features,audit=augment_clearance_views(snap,batch,(0,0,2.5),camera,clearance_mask(snap,.5),.5,[],0.)
    assert result is batch and not features and audit['unknown_support_cells']==0


def test_subvoxel_views_keep_whole_voxel_clearance_and_limits():
    from racer_rmappo.native_trajectory import ObservedMapGeometry
    snap,camera,_,old=setup()
    batch=replace(old,slots=old.slots+(None,)*29)
    safe=clearance_mask(snap,.5)
    result,features,audit=augment_clearance_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,
        subvoxel_offset_fraction=.48)
    views=[p for p in result.slots if p is not None and p.source=='clearance_view']
    assert views
    geometry=ObservedMapGeometry(snap)
    for pose in views:
        assert snap.spec.index(pose.position_m)==pose.frontier_index
        assert safe[pose.frontier_index]
        assert geometry.clearance(pose.position_m,.51)>=.5
        assert np.linalg.norm(np.asarray(pose.position_m)-snap.spec.center(pose.frontier_index))>0
    for invalid in (.5,-.1,float('nan')):
        with pytest.raises(ValueError,match='inside'):
            augment_clearance_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.,subvoxel_offset_fraction=invalid)
