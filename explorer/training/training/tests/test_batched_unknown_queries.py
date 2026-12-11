"""Exact query equivalence, including ordered set iteration used by float scoring."""
from itertools import product
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import MapSpec,FREE,UNKNOWN,OCCUPIED,ray_cells,first_unknown_cells_batched


def scalar(spec,state,starts,ends):
    hits=set()
    for start,end in zip(starts,ends):
        for c in ray_cells(spec,start,end):
            if state[c]==OCCUPIED:break
            if state[c]==UNKNOWN:hits.add(c);break
    return hits


@pytest.mark.parametrize('resolution,origin',[(.5,(-2.,-2.,-2.)),(.3,(-1.7,-.2,-3.1))])
def test_clipped_parallel_corner_zero_length_and_random_queries_exact(resolution,origin):
    spec=MapSpec(origin,(8,9,10),resolution);lo=np.asarray(origin);hi=spec.upper;rng=np.random.default_rng(19)
    pairs=[]
    for start in product((0.,1.,4.,8.),repeat=3):
        start=lo+np.asarray(start)*resolution
        for delta in ((0,0,0),(1,1,1),(-1,-1,-1),(0,8,0)):pairs.append((start,start+np.asarray(delta)*resolution))
    for axis in range(3):
        for face in (lo[axis],hi[axis]):
            for offset in (-1e-10,0.,1e-10):
                start=lo-resolution;end=hi+resolution;start[axis]=end[axis]=face+offset;pairs.append((start,end))
    pairs.extend(zip(rng.uniform(lo-3,hi+3,(500,3)),rng.uniform(lo-3,hi+3,(500,3))))
    starts,ends=np.asarray(pairs).transpose(1,0,2)
    for probability in ([.15,.8,.05],[.9,.05,.05],[0.,1.,0.]):
        state=rng.choice([UNKNOWN,FREE,OCCUPIED],spec.shape,p=probability);before=state.copy()
        for a,b in [(starts,ends),(ends[::-1],starts[::-1])]:
            old=scalar(spec,state,a,b);new=first_unknown_cells_batched(spec,state,a,b)
            assert old==new and list(old)==list(new)
        np.testing.assert_array_equal(state,before)


def test_wall_blocks_unknown_and_corner_is_not_a_collision_certificate():
    spec=MapSpec((0.,0.,0.),(8,8,8),1.);state=np.full(spec.shape,FREE,np.int8)
    state[2,:,:]=OCCUPIED;state[3:,:,:]=UNKNOWN
    assert first_unknown_cells_batched(spec,state,[[.5,.5,.5]],[[7.5,.5,.5]])==set()
    state[1,0,0]=UNKNOWN
    assert first_unknown_cells_batched(spec,state,[[.5,.5,.5]],[[7.5,.5,.5]])=={(1,0,0)}
    empty=np.empty((0,3));assert not first_unknown_cells_batched(spec,state,empty,empty)
    with pytest.raises(ValueError):first_unknown_cells_batched(spec,state,[[np.nan,0,0]],[[1,1,1]])
