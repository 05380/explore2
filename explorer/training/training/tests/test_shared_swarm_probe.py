import numpy as np
import pytest
from racer_rmappo.isaac_swarm_probe import reference_batch
from racer_rmappo.native_trajectory import PeerIntent,ObservedMapGeometry,certify_trajectory
from test_native_trajectory import line,limits,scene


def test_reference_batch_requires_all_drones_before_execution():
    plans={'a':line([-1.25,0,5],[-1.25,1,5],12.,drone='a'),
           'b':line([1.25,0,5],[1.25,1,5],12.,drone='b')}
    refs=reference_batch(plans,('a','b'),1.,limits(),np.array([-9,-9,1]),np.array([9,9,9]))
    assert len(refs)==2
    with pytest.raises(ValueError,match='every registered drone'):
        reference_batch({'a':plans['a']},('a','b'),1.,limits(),[-9]*3,[9]*3)
    with pytest.raises(ValueError,match='owner mismatch'):
        reference_batch({'a':plans['b'],'b':plans['a']},('a','b'),1.,limits(),[-9]*3,[9]*3)
    with pytest.raises(ValueError,match='predates'):
        reference_batch(plans,('a','b'),-1.,limits(),[-9]*3,[9]*3)


def test_second_drone_invalid_reference_is_not_ignored():
    good=line([-1.25,0,5],[-1.25,1,5],12.,drone='a')
    fast=line([1.25,0,5],[1.25,9,5],1.,drone='b')
    with pytest.raises(ValueError,match='vehicle limits'):
        reference_batch({'a':good,'b':fast},('a','b'),.5,limits(),[-9]*3,[9]*3)
    outside=line([1.25,0,15],[1.25,0,15],12.,drone='b')
    with pytest.raises(ValueError,match='outside bounds'):
        reference_batch({'a':good,'b':outside},('a','b'),.5,limits(),[-9]*3,[9]*3)


def test_two_drone_parallel_motion_certifies_but_joint_swap_does_not():
    l=limits();geometry=ObservedMapGeometry(scene())
    a=line([-1.25,-1,5],[-1.25,1,5],12.,drone='a')
    b=line([1.25,-1,5],[1.25,1,5],12.,drone='b')
    for own,peer in ((a,b),(b,a)):
        assert certify_trajectory(own,geometry,l,tracking_margin=.15,peers=[PeerIntent(peer,l.radius,0.,12.)])['passed']
    a=line([-1.25,-1,5],[1.25,1,5],12.,drone='a')
    b=line([1.25,-1,5],[-1.25,1,5],12.,drone='b')
    for own,peer in ((a,b),(b,a)):
        result=certify_trajectory(own,geometry,l,tracking_margin=.15,peers=[PeerIntent(peer,l.radius,0.,12.)])
        assert not result['passed'] and result['reason']=='PEER_SEPARATION'
