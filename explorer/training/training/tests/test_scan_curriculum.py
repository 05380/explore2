import math
import numpy as np
from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap
from racer_rmappo.exploration_planning import clearance_mask
from racer_rmappo.scan_curriculum import stationary_scan_candidates


def setup():
    m=ObservedVoxelMap(MapSpec((-6.,-6.,0.),(24,24,12),.5),'test')
    m.add_surveyed_launch_box([-2.5,-2.5,.5],[2.5,2.5,4.5]);snapshot=m.snapshot()
    safe=clearance_mask(snapshot,1.4937,mode='whole_voxel_euclidean')
    camera=dict(width=640,height=360,fx=577.296,fy=577.296,cx=319.5,cy=179.5,
        min_depth_m=.2,max_depth_m=5.,mount_position_body_m=[.25,0.,0.],forward_axis_body=[1.,0.,0.],up_axis_body=[0.,0.,1.])
    return snapshot,safe,camera


def make(anchor,cont=False):
    snap,safe,camera=setup()
    return stationary_scan_candidates(snap,[0.,0.,2.5],anchor,camera,safe,1.4937,drone_id='a',batch_sequence=0,bounds=([-5,-5,.5],[5,5,4.5]),continue_valid=cont)


def test_scan_padding_headings_and_mask():
    batch,features=make([0,0,2.5],True);poses=[p for p in batch.slots if p is not None]
    assert len(batch.slots)==64 and len(poses)==8 and len(features)==8
    assert all(p.position_m==(0.,0.,2.5) for p in poses)
    assert np.allclose([p.yaw_rad for p in poses],np.linspace(-math.pi,math.pi,8,endpoint=False))
    assert sum(batch.action_mask)==10 and all(not b for b in batch.action_mask[8:64])


def test_unknown_anchor_never_becomes_a_course_target():
    batch,features=make([4,0,2.5]);assert all(p is None for p in batch.slots)
    assert not features and sum(batch.action_mask)==1 and batch.action_mask[-1]


def test_direct_anchor_has_no_voxel_center_detour_and_rejects_unknown():
    from racer_rmappo.scan_curriculum import stationary_scan_route
    snap,_,_=setup();start=(0.,0.,2.5)
    route=stationary_scan_route(snap,start,start,1.4937,([-5,-5,.5],[5,5,4.5]))
    assert route.status=='OK' and route.length_m==0 and route.points==(start,start)
    assert stationary_scan_route(snap,start,(4.,0.,2.5),1.4937,None).status!='OK'


def test_direct_anchor_spline_stays_at_requested_position_while_rotating():
    from racer_rmappo.scan_curriculum import stationary_scan_route
    from racer_rmappo.native_trajectory import VehicleLimits,plan_bspline
    snap,_,_=setup();start=(0.,0.,2.5)
    limits=VehicleLimits((.4,.5,.25),1.5,2.,.5,.5,2.,1.,1.,1.)
    route=stationary_scan_route(snap,start,start,limits.obstacle_center_distance+.15,None)
    trajectory,certificate=plan_bspline(snap,route,limits,start_yaw=0.,goal_yaw=2.35619449,start_time=0.,tracking_margin=.15)
    assert certificate['passed']
    assert np.max(np.linalg.norm(trajectory.positions-np.array(start),axis=1))<1e-10


def test_local_moves_are_reachable_and_keep_padding_and_altitude():
    from racer_rmappo.scan_curriculum import local_move_candidates,local_move_route
    snap,safe,camera=setup();start=(0.,0.,2.5);bounds=([-5,-5,.5],[5,5,4.5])
    batch,features=local_move_candidates(snap,start,camera,safe,1.4937,drone_id='a',batch_sequence=0,bounds=bounds)
    poses=[p for p in batch.slots if p is not None]
    assert len(batch.slots)==64 and 8<=len(poses)<=20 and len(features)==len(poses)
    assert len({(p.position_m,p.yaw_rad) for p in poses})==len(poses)
    moving=[p for p in poses if math.dist(p.position_m,start)>.1]
    assert len({p.position_m for p in moving})==4
    for p in moving:
        assert .4<=math.dist(p.position_m,start)<=1.5 and p.position_m[2]==start[2]
        assert safe[snap.spec.index(p.position_m)]
        route=local_move_route(snap,start,p.position_m,1.4937,bounds,safe=safe)
        assert route.status=='OK' and len(route.points)>2
    hold=[p for p in poses if p.position_m==start]
    assert len(hold)==4 and all(p.path_length_m==0 for p in hold)
    assert sum(batch.action_mask)==len(poses)+1


def test_local_moves_cannot_leave_an_unobserved_launch():
    from racer_rmappo.scan_curriculum import local_move_candidates
    snap,_,camera=setup()
    m=ObservedVoxelMap(snap.spec,'unknown');snapshot=m.snapshot()
    safe=clearance_mask(snapshot,1.4937,mode='whole_voxel_euclidean')
    batch,features=local_move_candidates(snapshot,[0,0,2.5],camera,safe,1.4937,drone_id='a',batch_sequence=0,bounds=None)
    assert not features and all(p is None for p in batch.slots)
    assert sum(batch.action_mask)==1 and batch.action_mask[-1]


def test_local_positions_depend_on_geometry_not_information_credit():
    from dataclasses import replace
    from racer_rmappo.scan_curriculum import local_move_candidates
    snap,safe,camera=setup();changed=replace(snap,sensor_seen=np.ones_like(snap.sensor_seen))
    kwargs=dict(drone_id='a',batch_sequence=0,bounds=None)
    first,_=local_move_candidates(snap,[0,0,2.5],camera,safe,1.4937,**kwargs)
    second,_=local_move_candidates(changed,[0,0,2.5],camera,safe,1.4937,**kwargs)
    assert [(p.position_m,p.yaw_rad) for p in first.slots if p] == [(p.position_m,p.yaw_rad) for p in second.slots if p]
