from dataclasses import replace
from pathlib import Path
import math
import numpy as np
import pytest
import yaml
from racer_rmappo.exploration_mapping import MapSpec, MapSnapshot, FREE, UNKNOWN, OCCUPIED
from racer_rmappo.exploration_planning import ObservationPose, CandidateBatch
from racer_rmappo.exploration_mission import estimated_unknown_hits, rank_candidates
from racer_rmappo.native_trajectory import VehicleLimits


def setup():
    spec=MapSpec((-5.,-5.,0.),(20,20,12),.5)
    state=np.full(spec.shape,FREE,dtype=np.int8)
    state[16:]=UNKNOWN
    snap=MapSnapshot(spec,'test',1,0.,state,state==FREE,np.zeros_like(state,dtype=bool))
    root=Path(__file__).parents[2]/'configs'
    camera=yaml.safe_load((root/'isaac_single.yaml').read_text())['camera']
    limits=VehicleLimits.from_config(yaml.safe_load((root/'exploration_v3_vehicle.yaml').read_text()))
    a=ObservationPose('a',(0.,0.,2.5),0.,1.,'frontier_view',(15,10,5))
    b=ObservationPose('b',(0.,0.,2.5),math.pi,1.,'frontier_view',(1,10,5))
    batch=CandidateBatch('batch','test',1,(a,b,None),False)
    return snap,camera,limits,batch


def test_gain_stops_at_wall_and_does_not_modify_map():
    snap,camera,_,batch=setup()
    before=snap.state.copy()
    assert estimated_unknown_hits(snap,batch.slots[0],camera)>0
    np.testing.assert_array_equal(snap.state,before)
    snap.state[14,:,:]=OCCUPIED
    assert estimated_unknown_hits(snap,batch.slots[0],camera)==0


def test_repeated_pose_cooldown_expires_and_slot_identity_is_preserved():
    snap,camera,limits,batch=setup()
    history=[dict(position_m=(0,0,2.5),yaw_rad=0.,time_s=0.)]
    kwargs=dict(snapshot=snap,batch=batch,position=(-1,0,2.5),yaw=0.,camera=camera,
                history=history,limits=limits,cooldown_s=30.)
    assert rank_candidates(now=10.,**kwargs)==[]
    ranked=rank_candidates(now=31.,**kwargs)
    assert len(ranked)==1 and ranked[0]['index']==0
    assert batch.resolve(ranked[0]['index'],batch.batch_id).candidate_id=='a'


def test_stale_batch_is_not_reinterpreted():
    snap,camera,limits,batch=setup()
    with pytest.raises(ValueError,match='identity'):
        rank_candidates(replace(snap,revision=2),batch,(-1,0,2.5),0,camera,[],0,limits)


def test_distant_gateway_retained_without_local_gain():
    snap,camera,limits,batch=setup()
    gateway=replace(batch.slots[1],source='route_node')
    batch=replace(batch,slots=(None,gateway,None))
    ranked=rank_candidates(snap,batch,(-1,0,2.5),0,camera,[],0,limits)
    assert ranked[0]['index']==1 and ranked[0]['estimated_unknown_hits']==0


def test_active_scan_uses_fixed_heading_and_known_space():
    from racer_rmappo.exploration_mission import make_active_scan_poses
    snap,_,_,_=setup()
    poses=make_active_scan_poses(snap,(0.,0.,2.5),math.pi/2,.75,(2.25,2.75),(-.5,.5))
    assert len(poses)==8 and len({p.candidate_id for p in poses})==8
    assert all(p.yaw_rad==math.pi/2 and p.source=='active_sweep' for p in poses)
    assert poses[0].position_m[1] < poses[1].position_m[1]
    assert poses[2].position_m[2] > poses[1].position_m[2]
    with pytest.raises(ValueError,match='free space'):
        make_active_scan_poses(snap,(4.,0.,2.5),0.,.75,(2.25,2.75),(0.,))


def test_gain_and_gain_rate_are_explicit_separate_baselines(monkeypatch):
    import racer_rmappo.exploration_mission as module
    snap,camera,limits,batch=setup()
    near=replace(batch.slots[0],candidate_id='near',path_length_m=1.)
    far=replace(batch.slots[0],candidate_id='far',path_length_m=8.)
    batch=replace(batch,slots=(near,far,None))
    monkeypatch.setattr(module,'estimated_unknown_hits',lambda _,pose,__: 10 if pose.candidate_id=='near' else 20)
    args=(snap,batch,(-1,0,2.5),0.,camera,[],0.,limits)
    assert rank_candidates(*args,utility_mode='gain_rate')[0]['candidate_id']=='near'
    assert rank_candidates(*args,utility_mode='gain')[0]['candidate_id']=='far'
    with pytest.raises(ValueError,match='utility'):
        rank_candidates(*args,utility_mode='unrecognized')


def test_explicit_diagnostic_scan_preserves_pose_and_rejects_unknown_or_bad_input():
    from racer_rmappo.exploration_mission import make_explicit_scan_poses
    snap,_,_,_=setup()
    poses=make_explicit_scan_poses(snap,[dict(position_m=[0,0,2.5],yaw_rad=1.2)])
    assert poses[0].position_m==(0.,0.,2.5) and poses[0].yaw_rad==1.2
    assert poses[0].source=='active_sweep'
    with pytest.raises(ValueError,match='free space'):
        make_explicit_scan_poses(snap,[dict(position_m=[4,0,2.5],yaw_rad=0)])
    with pytest.raises(ValueError,match='invalid'):
        make_explicit_scan_poses(snap,[dict(position_m=[0,0,2.5],yaw_rad=float('nan'))])
    with pytest.raises(ValueError,match='nonempty'):
        make_explicit_scan_poses(snap,[])
