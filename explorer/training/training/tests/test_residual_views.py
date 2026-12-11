import numpy as np
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,CandidateBatch,ObservationPose
from racer_rmappo.active_observation import first_unknown_cells
from racer_rmappo.residual_views import propose_residual_views,augment_residual_views
import pytest


def fixture(wall=False):
    spec=MapSpec((-10.,-10.,0.),(40,40,10),.5)
    state=np.full(spec.shape,FREE,np.int8);target=(24,20,0);state[target]=UNKNOWN
    if wall:state[20,:,:]=OCCUPIED
    seen=np.ones(spec.shape,bool);prior=np.zeros(spec.shape,bool)
    snapshot=MapSnapshot(spec,'episode',4,1.,state,seen,prior)
    camera=dict(width=640,height=360,fx=577.296,fy=577.296,cx=319.5,cy=179.5,
        min_depth_m=.2,max_depth_m=10.,mount_position_body_m=[.25,0.,0.],
        forward_axis_body=[1.,0.,0.],up_axis_body=[0.,0.,1.])
    mask=np.zeros(spec.shape,bool);mask[target]=True
    bounds=([-9.35,-9.35,.65],[9.35,9.35,4.35])
    safe=clearance_mask(snapshot,1.5,bounds,mode='whole_voxel_euclidean')
    return snapshot,mask,safe,camera,bounds,target


def test_low_residual_gets_distant_visible_safe_proposals_without_map_mutation():
    s,mask,safe,camera,bounds,target=fixture();before=s.state.copy()
    poses,audit=propose_residual_views(s,mask,[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds,max_views=4)
    assert poses and audit['proposal_count']<=4
    for p in poses:
        assert safe[s.spec.index(p.position_m)] and p.path_length_m<=8.
        assert target in first_unknown_cells(s,p,camera,stride=8)
        # The short frontier standoff sphere misses these fixed-camera views.
        assert np.linalg.norm(np.asarray(p.position_m)-s.spec.center(target))>3.
    np.testing.assert_array_equal(s.state,before)
    assert s.sensor_seen[target]  # observed but uncertain cells must be revisitable


def test_obstacle_occlusion_and_disconnected_component_cannot_be_bypassed():
    s,mask,safe,camera,bounds,target=fixture(wall=True)
    poses,audit=propose_residual_views(s,mask,[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds,max_views=4)
    assert not poses and audit['reason']=='NO_VISIBLE_REACHABLE_POSE'


def test_no_residual_or_large_region_never_triggers_tail_search():
    s,mask,safe,camera,bounds,target=fixture()
    poses,audit=propose_residual_views(s,np.zeros_like(mask),[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds)
    assert not poses and audit['reason']=='NO_RESIDUALS'
    s.state[24:27,20:23,0]=UNKNOWN;mask[24:27,20:23,0]=True
    poses,audit=propose_residual_views(s,mask,[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds,max_targets=8)
    assert not poses and audit['reason']=='TOO_MANY_RESIDUALS'


def test_adapter_retains_action_count_continue_identity_and_original_slots():
    s,mask,safe,camera,bounds,target=fixture()
    original=ObservationPose('old',(-4.25,.25,2.25),0.,0.,'task_view',(11,20,4))
    batch=CandidateBatch('batch','episode',4,(original,)+(None,)*63,True)
    features={'old':{'estimated_unknown_hits':1}}
    new,new_features,audit=augment_residual_views(s,batch,features,mask,[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds,max_views=4)
    assert len(new.slots)==64 and new.continue_valid and new.batch_id!=batch.batch_id
    assert original in new.slots and audit['proposal_count']>0
    assert new_features['old']==features['old'] and len(features)==1
    with pytest.raises(ValueError,match='identity'):
        augment_residual_views(s,CandidateBatch('bad','other',4,batch.slots,True),features,mask,
            [-4.25,.25,2.25],safe,camera,clearance_m=1.5,bounds=bounds)


def test_full_batch_retains_all_original_task_entry_slots(monkeypatch):
    import racer_rmappo.residual_views as module
    s,mask,safe,camera,bounds,target=fixture()
    ordinary=[ObservationPose(f'ordinary_{i}',(-4.25,i*.01,2.25),0.,0.,'frontier_view',(11,20,4)) for i in range(48)]
    tasks=[ObservationPose(f'task_{i}',(2.25,i*.01,2.25),0.,0.,'task_view',(24,20,4)) for i in range(16)]
    residual=[ObservationPose(f'residual_{i}',(-5.25,i*.01,2.25),0.,0.,'task_residual_view',target) for i in range(8)]
    monkeypatch.setattr(module,'propose_residual_views',lambda *a,**k:(residual,{'proposal_count':8}))
    monkeypatch.setattr(module,'first_unknown_cells',lambda *a,**k:set())
    batch=CandidateBatch('batch','episode',4,tuple(ordinary+tasks),True)
    new,_,audit=augment_residual_views(s,batch,{},mask,[-4.25,.25,2.25],safe,camera,
        clearance_m=1.5,bounds=bounds)
    assert len(new.slots)==64 and all(p in new.slots for p in tasks+residual)
    assert new.slots[:40]==tuple(ordinary[:40]) and audit['proposal_count']==8


def test_explicit_protocol_rejects_unsupported_sensor_grid_and_budgets():
    from racer_rmappo.residual_views import validate_config,DEFAULT_CONFIG
    assert validate_config(dict(DEFAULT_CONFIG))==DEFAULT_CONFIG
    for key,value in [('fusion_stride',16),('max_targets',64),('max_views',0),('max_views',True),('version','unversioned')]:
        with pytest.raises(ValueError):validate_config(dict(DEFAULT_CONFIG,**{key:value}))
