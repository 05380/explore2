from dataclasses import replace
from itertools import product
import math
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,OCCUPIED,UNKNOWN
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,astar
from racer_rmappo.native_trajectory import ObservedMapGeometry,plan_bspline
from test_native_trajectory import limits,scene


def box_oracle(snapshot,required):
    """Independent all-pairs AABB distances, including the map exterior."""
    spec=snapshot.spec
    blocked=np.argwhere(snapshot.state!=FREE)
    low=np.asarray(spec.origin)+blocked*spec.resolution
    high=low+spec.resolution
    expected=np.zeros(spec.shape,dtype=bool)
    for cell in np.ndindex(spec.shape):
        if snapshot.state[cell]!=FREE:
            continue
        a=np.asarray(spec.origin)+np.asarray(cell)*spec.resolution;b=a+spec.resolution
        boundary=min(np.min(a-spec.origin),np.min(spec.upper-b))
        distances=np.linalg.norm(np.maximum(np.maximum(low-b,a-high),0.),axis=1)
        expected[cell]=min(boundary,distances.min(initial=np.inf))>=required
    return expected


@pytest.mark.parametrize('required',[0.,.37,.5,.78,1.0,1.493693177121688])
def test_whole_voxel_mask_matches_all_pairs_box_geometry(required):
    rng=np.random.default_rng(13)
    spec=MapSpec((-2.,-2.,0.),(11,12,10),.5)
    state=np.full(spec.shape,FREE,np.int8)
    state[tuple(rng.integers((0,0,0),spec.shape,size=(8,3)).T)]=UNKNOWN
    state[8,9,7]=OCCUPIED
    snap=MapSnapshot(spec,'oracle',1,0.,state,state==FREE,np.zeros_like(state,bool))
    original=state.copy()
    actual=clearance_mask(snap,required,mode='whole_voxel_euclidean')
    np.testing.assert_array_equal(actual,box_oracle(snap,required))
    np.testing.assert_array_equal(state,original)
    assert np.all(~clearance_mask(snap,required) | actual)


def test_removes_unnecessary_diagonal_corner_but_not_center_only_clearance():
    spec=MapSpec((0.,0.,0.),(12,12,12),.5);state=np.full(spec.shape,FREE,np.int8)
    state[7,7,7]=UNKNOWN
    snap=MapSnapshot(spec,'corner',1,0.,state,state==FREE,np.zeros_like(state,bool))
    required=1.493693177121688
    assert not clearance_mask(snap,required)[4,4,4]
    assert clearance_mask(snap,required,mode='whole_voxel_euclidean')[4,4,4]
    geometry=ObservedMapGeometry(snap)
    for offset in product((-.249999,.249999),repeat=3):
        assert geometry.clearance(spec.center((4,4,4))+offset,3.)>=required
    state[7,4,4]=OCCUPIED
    geometry=ObservedMapGeometry(snap)
    assert geometry.clearance(spec.center((4,4,4)),3.)>=1.15
    assert not clearance_mask(snap,1.15,mode='whole_voxel_euclidean')[4,4,4]


def test_six_neighbor_route_and_optimized_curve_have_independent_clearance():
    snap=scene();snap.state[19:21,15:25,:]=UNKNOWN;l=limits();required=l.obstacle_center_distance+.15
    route=astar(snap,[-4,0,5],[4,0,5],required,clearance_mode='whole_voxel_euclidean')
    assert route.status=='OK'
    geom=ObservedMapGeometry(snap)
    for a,b in zip(route.points[:-1],route.points[1:]):
        assert min(geom.clearance(p,required+.1) for p in np.linspace(a,b,25))>=required
    trajectory,certificate=plan_bspline(snap,route,l,start_yaw=0.,goal_yaw=0.,start_time=0.,acceleration_fraction=.7)
    assert trajectory is not None and certificate['passed'],certificate
    assert certificate['obstacle_surface_gap_lower_bound_m']>=l.obstacle_gap+.15


def test_mode_validation_and_shared_support_stencil():
    from racer_rmappo.active_observation import missing_clearance_support
    snap=scene();snap.state[24:]=UNKNOWN;required=limits().obstacle_center_distance+.15
    safe=clearance_mask(snap,required,mode='whole_voxel_euclidean')
    weights,_,_,eligible=missing_clearance_support(snap,safe,[-2,0,5],required,clearance_mode='whole_voxel_euclidean')
    assert weights and eligible
    after=replace(snap,state=snap.state.copy())
    for cell in weights:
        assert snap.state[cell]==UNKNOWN
        after.state[cell]=FREE
    expanded=clearance_mask(after,required,mode='whole_voxel_euclidean')
    assert int((expanded&~safe).sum())>=eligible
    with pytest.raises(ValueError,match='mode'):
        clearance_mask(snap,required,mode='point_center')
    for res,margin in ((0.,1.),(.5,-1.),(.5,float('nan'))):
        with pytest.raises(ValueError):clearance_offsets(res,margin,'whole_voxel_euclidean')
