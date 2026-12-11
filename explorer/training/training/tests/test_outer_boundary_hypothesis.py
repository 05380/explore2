"""A projection tolerance must never create obstacles from MISS or distant hits."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from review_map_outer_boundary import boundary_hit_indices
from racer_rmappo.exploration_mapping import MapSpec


@pytest.mark.parametrize('axis',[0,1,2])
@pytest.mark.parametrize('upper',[False,True])
def test_only_near_outer_hit_is_retained(axis,upper):
    spec=MapSpec((-3.,-2.,0.),(12,10,8),.5)
    points=np.tile(np.asarray(spec.origin)+.75,(5,1))
    face=spec.upper[axis] if upper else spec.origin[axis];sign=1 if upper else -1
    points[:,axis]=face+sign*np.array([3e-7,3e-7,.001,-.01,0.])
    hits=np.array([True,False,True,True,True])
    original=points.copy();indices,adjusted=boundary_hit_indices(spec,points,hits,1e-5)
    assert len(indices)==3
    assert adjusted==(2 if upper else 1)
    assert np.all(indices[:,axis]==(spec.shape[axis]-1 if upper else 0))
    np.testing.assert_array_equal(points,original)


def test_internal_faces_and_empty_frames_are_unchanged():
    spec=MapSpec((-3.,-2.,0.),(12,10,8),.5)
    points=np.array([[0.,0.,1.-1e-7],[0.,0.,1.+1e-7]])
    indices,n=boundary_hit_indices(spec,points,np.ones(2,bool),1e-5)
    np.testing.assert_array_equal(indices,np.floor((points-spec.origin)/.5).astype(int))
    assert n==0
    indices,n=boundary_hit_indices(spec,np.empty((0,3)),np.empty(0,bool),1e-5)
    assert indices.shape==(0,3) and n==0
    with pytest.raises(ValueError):boundary_hit_indices(spec,points,np.ones(2,bool),.1)
