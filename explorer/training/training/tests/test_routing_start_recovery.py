"""Continuous routing entry without weakening the whole-voxel graph."""
from pathlib import Path
import json,math
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import (clearance_mask,_reachable,routing_start,
    _segment_box_distances,_certified_start_segment,astar,generate_candidates)
from racer_rmappo.native_trajectory import ObservedMapGeometry,plan_bspline
from racer_rmappo.execution_feedback import ReachabilityLedger
from test_native_trajectory import limits,scene


def captured():
    path=Path(__file__).parent/'fixtures/routing_start_boundary.npz'
    meta=json.loads(path.with_suffix('.json').read_text());mc=meta['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(path) as f:
        snapshot=MapSnapshot(spec,meta['episode_id'],meta['revision'],meta['time_s'],f['state'],f['sensor_seen'],f['trusted_launch'])
    return snapshot,meta


def test_exact_segment_box_distance_including_thin_obstacle_and_tangent():
    lower=np.array([[.49999,-.001,-.001],[.1,.2,.3],[.5,0.,0.]])
    upper=lower+np.array([[.00002,.002,.002],[.2,.3,.4],[.01,.1,.1]])
    actual=_segment_box_distances([0,0,0],[1,0,0],lower,upper)
    np.testing.assert_allclose(actual,[0.,math.sqrt(.2**2+.3**2),0.],atol=1e-13)
    rng=np.random.default_rng(614)
    for _ in range(30):
        a,b=rng.uniform(-2,2,(2,3));lo=rng.uniform(-2,2,(30,3));hi=lo+rng.uniform(.001,1,(30,3))
        exact=_segment_box_distances(a,b,lo,hi)
        points=np.linspace(a,b,4001)
        sampled=np.linalg.norm(np.maximum(np.maximum(lo[:,None]-points,points-hi[:,None]),0.),axis=-1).min(axis=1)
        # Independent dense evaluation bounds the true distance by Lipschitz.
        assert np.all(exact <= sampled+1e-12)
        assert np.all(exact >= sampled-math.dist(a,b)/8000-1e-12)
        np.testing.assert_allclose(exact,_segment_box_distances(b,a,lo,hi),atol=1e-12)
    np.testing.assert_allclose(_segment_box_distances([0,0,0],[0,0,0],lower,upper),np.linalg.norm(np.maximum(np.maximum(lower,-upper),0.),axis=1))


def test_recorded_nine_mm_cell_crossing_recovers_without_mutating_map():
    s,m=captured();start=m['position_m'];c=m['required_center_clearance_m'];bounds=m['bounds']
    safe=clearance_mask(s,c,bounds,mode='whole_voxel_euclidean');before=s.state.copy();safe_before=safe.copy()
    assert not safe[s.spec.index(start)]
    assert ObservedMapGeometry(s).clearance(start,c+.1)>c
    assert _reachable(s,safe,start)==({}, {})
    parents,distances=_reachable(s,safe,start,start_clearance_m=c,bounds=bounds)
    assert len(parents)==32
    root=next(cell for cell,parent in parents.items() if parent is None)
    assert distances[root]==pytest.approx(math.dist(start,s.spec.center(root)))
    for cell in parents:
        route=astar(s,start,s.spec.center(cell),c,bounds,safe=safe,continuous_start_recovery=True)
        assert route.status=='OK' and route.points[0]==tuple(start)
        assert route.points[1]==tuple(s.spec.center(root))
        assert route.length_m==pytest.approx(distances[cell])
    np.testing.assert_array_equal(s.state,before);np.testing.assert_array_equal(safe,safe_before)
    # Goal endpoints still need a certified whole cell.
    assert astar(s,s.spec.center(root),start,c,bounds,safe=safe,continuous_start_recovery=True).status=='UNSAFE_ENDPOINT'
    assert astar(s,start,s.spec.center(root),c,bounds,safe=safe).status=='UNSAFE_ENDPOINT'
    route=astar(s,start,(.25,-.25,2.25),c,bounds,safe=safe,continuous_start_recovery=True)
    trajectory,certificate=plan_bspline(s,route,limits(),start_yaw=0.,goal_yaw=0.,start_time=m['time_s'],acceleration_fraction=.7)
    assert trajectory is not None and certificate['passed'],certificate
    assert certificate['obstacle_surface_gap_lower_bound_m']>=limits().obstacle_gap+.15


def test_normal_safe_root_and_candidates_stay_identical():
    import yaml
    s,m=captured();c=m['required_center_clearance_m'];bounds=m['bounds'];start=(.25,.25,2.25)
    safe=clearance_mask(s,c,bounds,mode='whole_voxel_euclidean')
    assert _reachable(s,safe,start)==_reachable(s,safe,start,start_clearance_m=c,bounds=bounds)
    camera=yaml.safe_load((Path(__file__).parents[2]/'configs/isaac_single.yaml').read_text())['camera']
    kwargs=dict(clearance_m=c,bounds=bounds,camera=camera,clearance_mode='whole_voxel_euclidean',standoff_m=3.)
    assert generate_candidates(s,start,**kwargs)==generate_candidates(s,start,**kwargs,continuous_start_recovery=True)
    recovered=generate_candidates(s,m['position_m'],**kwargs,continuous_start_recovery=True)
    assert any(p is not None for p in recovered.slots)
    assert not any(p is not None for p in generate_candidates(s,m['position_m'],**kwargs).slots)


@pytest.mark.parametrize('blocked',[UNKNOWN,OCCUPIED])
def test_connector_rejects_blocked_middle_even_with_safe_endpoints(blocked):
    s=scene();s.state[20,20,10]=blocked
    a,b=[-1,.25,5.25],[1.5,.25,5.25]
    g=ObservedMapGeometry(s)
    assert g.clearance(a,2.)>.4 and g.clearance(b,2.)>.4
    assert not _certified_start_segment(s,a,b,.4)


def test_outside_bounds_map_edge_invalid_points_and_distant_roots_rejected():
    s,m=captured();c=m['required_center_clearance_m'];bounds=m['bounds'];start=m['position_m']
    safe=clearance_mask(s,c,bounds,mode='whole_voxel_euclidean')
    for p in ((-14.9,0,2.5),(math.nan,0,2.5),(-20,0,2.5)):
        assert routing_start(s,safe,p,start_clearance_m=c,bounds=bounds) is None
    assert routing_start(s,safe,start,start_clearance_m=c,bounds=((-1,0,1),(1,1,4))) is None
    only_far=np.zeros_like(safe);only_far[28,31,5]=True
    assert routing_start(s,only_far,start,start_clearance_m=c,bounds=bounds) is None
    for invalid in (0.,-1.,math.nan,math.inf):
        with pytest.raises(ValueError):routing_start(s,safe,start,start_clearance_m=invalid)


def test_ledger_rechecks_connector_inside_the_same_uncertified_voxel():
    s,m=captured();c=m['required_center_clearance_m'];bounds=m['bounds'];start=m['position_m']
    safe=clearance_mask(s,c,bounds,mode='whole_voxel_euclidean');bad=[start[0],-1.49,start[2]]
    assert s.spec.index(bad)==s.spec.index(start)
    assert routing_start(s,safe,bad,start_clearance_m=c,bounds=bounds) is None
    ledger=ReachabilityLedger(s,safe,bad,start_clearance_m=c,bounds=bounds)
    ledger.update(s,safe,start);assert len(ledger.current)==32
    ledger.update(s,safe,bad);assert len(ledger.current)==0
    ledger.update(s,safe,start);assert len(ledger.current)==32 and ledger.total_new==32 and not ledger.last_new
