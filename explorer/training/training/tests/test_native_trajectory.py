import math
from pathlib import Path
import numpy as np
import pytest
import yaml
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,OCCUPIED,UNKNOWN
from racer_rmappo.exploration_planning import Route,astar
from racer_rmappo.native_trajectory import (VehicleLimits,BSplineTrajectory,ObservedMapGeometry,
    PeerIntent,open_knots,basis_matrix,certify_trajectory,plan_bspline,_start_controls)


def limits():
    return VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))


def scene():
    spec=MapSpec((-10.,-10.,0.),(40,40,20),.5)
    state=np.full(spec.shape,FREE,dtype=np.int8)
    return MapSnapshot(spec,'test',1,0.,state,state==FREE,np.zeros_like(state,dtype=bool))


def line(start,end,duration=12.,t0=0.,yaw0=0.,yaw1=0.,drone='a'):
    k=open_knots(14,5,duration)
    q=np.linspace(start,end,14);q[:3]=start;q[-3:]=end
    yaw=np.linspace(yaw0,yaw1,14);yaw[:3]=yaw0;yaw[-3:]=yaw1
    return BSplineTrajectory(k,q,yaw,t0,drone_id=drone,episode_id='test',map_revision=1)


def test_vehicle_gap_includes_both_hulls():
    l=limits()
    assert l.radius==pytest.approx(.3436931771)
    assert l.obstacle_center_distance==pytest.approx(1.3436931771)
    assert l.peer_center_distance(l.radius)==pytest.approx(1.6873863542)


def test_basis_partition_unity_and_stationary_endpoints():
    t=line([0,0,5],[3,2,6],yaw1=1.)
    b=basis_matrix(t.knots,5,np.linspace(0,t.duration,201))
    np.testing.assert_allclose(b.sum(axis=1),1.,atol=1e-12)
    assert b.min()>=-1e-12
    for at in (0,t.duration,t.duration+5):
        r=t.sample(at)
        np.testing.assert_allclose(r.velocity,0.,atol=1e-10)
        np.testing.assert_allclose(r.acceleration,0.,atol=1e-10)
        assert abs(r.yaw_rate)<1e-10
    np.testing.assert_allclose(t.sample(0).position,[0,0,5])
    np.testing.assert_allclose(t.sample(t.duration).position,[3,2,6])


def test_derivatives_match_finite_difference_and_nonzero_start_state():
    t=line([0,0,5],[3,2,6]);q=t.positions.copy()
    v=np.array([.2,-.1,.05]);a=np.array([.1,0,-.1])
    _start_controls(q,t.knots,v,a)
    t=BSplineTrajectory(t.knots,q,t.yaws,0.,episode_id='test',map_revision=1)
    np.testing.assert_allclose(t.sample(0).velocity,v,atol=1e-10)
    np.testing.assert_allclose(t.sample(0).acceleration,a,atol=1e-10)
    h=1e-4
    for at in np.linspace(.3,11.5,10):
        prev,nxt=t.sample(at-h),t.sample(at+h);r=t.sample(at)
        np.testing.assert_allclose((nxt.position-prev.position)/(2*h),r.velocity,atol=1e-7)
        np.testing.assert_allclose((nxt.velocity-prev.velocity)/(2*h),r.acceleration,atol=1e-7)


def test_clearance_is_voxel_surface_distance_and_unknown_blocks():
    s=scene();s.state[20,20,10]=UNKNOWN
    geom=ObservedMapGeometry(s)
    assert geom.clearance([-.4,.25,5.25],3.)==pytest.approx(.4)
    assert geom.clearance([.1,.2,5.1],3.)==0.
    assert geom.clearance([-9.9,-5,5],3.)==pytest.approx(.1)
    assert geom.clearance([-10.1,-5,5],3.)<0


def test_continuous_checker_catches_wall_between_coarse_samples():
    s=scene();s.state[20,:,:]=OCCUPIED
    t=line([-4,0,5],[4,0,5],duration=30.)
    r=certify_trajectory(t,ObservedMapGeometry(s),limits(),interval_s=30.)
    assert not r['passed'] and r['reason']=='BLOCKED_OR_UNKNOWN'


def test_vertical_limit_is_not_replaced_by_total_speed_limit():
    t=line([0,0,3],[0,0,6],duration=10.)
    b=t.derivative_bounds()
    assert b['speed']<2. and b['ascent']>.5
    r=certify_trajectory(t,ObservedMapGeometry(scene()),limits())
    assert not r['passed'] and r['reason']=='DYNAMIC_LIMIT'


def test_future_time_peer_collision_and_stale_intents_rejected():
    s=scene();l=limits();self_t=line([-4,0,5],[4,0,5],30.,drone='a')
    other=line([0,-4,5],[0,4,5],30.,drone='b')
    p=PeerIntent(other,l.radius,0.,30.)
    r=certify_trajectory(self_t,ObservedMapGeometry(s),l,peers=(p,))
    assert not r['passed'] and r['reason']=='PEER_SEPARATION'
    stale=PeerIntent(other,l.radius,-2.,30.)
    r=certify_trajectory(self_t,ObservedMapGeometry(s),l,peers=(stale,))
    assert not r['passed'] and r['reason']=='PEER_IDENTITY_OR_TIME_INVALID'


@pytest.mark.parametrize('center_distance,tracking_margin,passed', [
    (1.2, 0., False),   # More than 1 m between centers still violates hull gap.
    (1.8, 0., True),
    (1.8, .15, False), # Both drones need their own tracking allowance.
    (2.0, .15, True),
])
def test_peer_surface_gap_not_just_center_distance(center_distance,tracking_margin,passed):
    s=scene();l=limits();a=line([0,0,5],[0,0,5],4.,drone='a')
    b=line([center_distance,0,5],[center_distance,0,5],4.,drone='b')
    r=certify_trajectory(a,ObservedMapGeometry(s),l,tracking_margin=tracking_margin,
                         peers=(PeerIntent(b,l.radius,0.,4.),))
    assert r['passed']==passed
    if passed:
        assert r['peer_surface_gap_lower_bound_m']>=1.+2*tracking_margin
    else:
        assert r['reason']=='PEER_SEPARATION'


def test_wrong_map_epoch_rejected():
    from dataclasses import replace
    s=replace(scene(),episode_id='other')
    assert certify_trajectory(line([0,0,5],[1,0,5]),ObservedMapGeometry(s),limits())['reason']=='MAP_IDENTITY_MISMATCH'


def test_optimizer_outputs_certified_motion_and_short_yaw_wrap():
    s=scene();l=limits()
    route=astar(s,[-2,0,5],[2,0,5.5],l.obstacle_center_distance+.15)
    t,r=plan_bspline(s,route,l,start_yaw=3.1,goal_yaw=-3.1,start_time=0.)
    assert t is not None and r['passed'],r
    assert abs(t.yaws[-1]-t.yaws[0])<.1
    assert all(x['final_cost']<=x['initial_cost']+1e-6 for x in r['optimization'])
    assert t.derivative_bounds()['ascent']<=.5
    np.testing.assert_allclose(t.sample(t.end_time).position,route.points[-1],atol=1e-8)


def test_optimizer_routes_around_wall_not_through_it():
    s=scene();s.state[19:21,15:25,:]=OCCUPIED
    l=limits();route=astar(s,[-4,0,5],[4,0,5],l.obstacle_center_distance+.15)
    assert route.status=='OK'
    t,r=plan_bspline(s,route,l,start_yaw=0,goal_yaw=0,start_time=0.)
    assert t is not None and r['passed'],r
    samples=np.array([t.sample(x).position for x in np.linspace(0,t.duration,100)])
    assert np.abs(samples[:,1]).max()>3.5


def test_wait_brakes_without_velocity_jump_and_then_holds():
    from racer_rmappo.native_trajectory import plan_braking_trajectory
    s=scene();l=limits();v=np.array([1.,.2,.1])
    t,r=plan_braking_trajectory(s,[0,0,5],v,.4,.2,3.,l)
    assert t is not None and r['passed'],r
    np.testing.assert_allclose(t.sample(3.).velocity,v,atol=1e-8)
    assert t.sample(3.).yaw_rate==pytest.approx(.2)
    np.testing.assert_allclose(t.sample(t.end_time).velocity,0.,atol=1e-8)
    np.testing.assert_allclose(t.sample(t.end_time+2).position,t.sample(t.end_time).position)
    assert t.sample(t.end_time).position[0]>0


def test_wait_rejects_infeasible_stop_instead_of_teleporting():
    from racer_rmappo.native_trajectory import plan_braking_trajectory
    s=scene();s.state[25,:,:]=OCCUPIED
    t,r=plan_braking_trajectory(s,[.5,0,5],[2.,0,0],0.,0.,0.,limits())
    assert t is None and not r['passed']


def test_reference_acceleration_headroom_preserves_physical_limit():
    s=scene();l=limits()
    route=astar(s,[-3,0,5],[3,0,5],l.obstacle_center_distance+.15)
    t,r=plan_bspline(s,route,l,start_yaw=0.,goal_yaw=0.,start_time=0.,acceleration_fraction=.7)
    assert t is not None and r['passed'],r
    assert t.derivative_bounds()['acceleration']<=.7*l.acceleration+1e-6
    assert l.acceleration==2.0
    with pytest.raises(ValueError,match='fraction'):
        plan_bspline(s,route,l,start_yaw=0.,goal_yaw=0.,start_time=0.,acceleration_fraction=1.1)


def test_native_forest_route_retiming_preserves_shape_and_initial_velocity():
    """Regression: a real exterior route previously grew to 58 s and failed."""
    import json
    from pathlib import Path
    import yaml
    from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
    from racer_rmappo.exploration_planning import Route
    from racer_rmappo.native_trajectory import VehicleLimits,plan_bspline
    folder=Path(__file__).parent/'fixtures'
    case=json.loads((folder/'forest_retiming_case.json').read_text())
    data=np.load(folder/'forest_retiming_map.npz')
    spec=MapSpec(tuple(data['origin']),tuple(data['state'].shape),float(data['resolution']))
    snapshot=MapSnapshot(spec,'retiming',1,0.,data['state'],data['sensor_seen'],data['trusted_launch'])
    route=Route('OK',1,tuple(tuple(p) for p in case['route']['points']),case['route']['length_m'])
    limits=VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))
    trajectory,certificate=plan_bspline(snapshot,route,limits,start_yaw=case['start_yaw_rad'],
        goal_yaw=case['goal_yaw_rad'],start_time=0.,velocity=case['velocity_mps'],
        tracking_margin=.15,acceleration_fraction=case['reference_acceleration_fraction'])
    assert trajectory is not None and certificate['passed']
    assert trajectory.duration<30.  # The actual mission's goal timeout budget.
    np.testing.assert_allclose(trajectory.sample(0.).velocity,case['velocity_mps'],atol=1e-9)
    np.testing.assert_allclose(trajectory.sample(0.).acceleration,0.,atol=1e-9)
    assert certificate['obstacle_surface_gap_lower_bound_m']>=limits.obstacle_gap+.15
    assert trajectory.derivative_bounds()['acceleration']<=limits.acceleration*.7*1.001
