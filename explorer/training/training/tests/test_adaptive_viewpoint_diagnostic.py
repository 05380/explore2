import numpy as np
from racer_rmappo.exploration_mapping import MapSpec, MapSnapshot, FREE, UNKNOWN
from racer_rmappo.viewpoint_diagnostic import adaptive_corner_poses


def test_extrema_stay_in_supplied_irregular_component():
    spec = MapSpec((-3.,-3.,0.),(12,12,10),.5)
    state = np.full(spec.shape,UNKNOWN,dtype=np.int8)
    cells = {(4,4,4),(4,5,4),(4,6,4),(5,4,4),(6,4,4)}
    for c in cells: state[c] = FREE
    snap = MapSnapshot(spec,'test',0,0.,state,state==FREE,np.zeros_like(state,dtype=bool))
    seen = set()
    poses = adaptive_corner_poses(snap,cells,seen)
    assert poses and len(poses)<=64
    assert all(spec.index(p.position_m) in cells for p in poses)
    assert len({(*p.position_m,p.yaw_rad) for p in poses})==len(poses)
    assert adaptive_corner_poses(snap,cells,seen)==[]
    assert adaptive_corner_poses(snap,[],set())==[]


def test_initial_box_matches_existing_dense_sweep_positions():
    import itertools
    spec = MapSpec((-3.,-3.,0.),(12,12,10),.5)
    state = np.full(spec.shape,FREE,dtype=np.int8)
    snap = MapSnapshot(spec,'test',0,0.,state,state==FREE,np.zeros_like(state,dtype=bool))
    cells = set(itertools.product(range(4,8),range(4,8),range(4,6)))
    poses = adaptive_corner_poses(snap,cells,set())
    expected = set(itertools.product((-.99,.99),(-.99,.99),(2.01,2.99)))
    assert len(poses)==64
    assert {tuple(np.round(p.position_m,8)) for p in poses}==expected
