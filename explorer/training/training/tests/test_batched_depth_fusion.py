import math
import numpy as np
import pytest
import torch

from racer_rmappo.batched_depth_fusion import (
    depth_update_masks_batched,first_unknown_cells_many_torch,
    project_depth_rays_batched,ray_cells_mask_batched)
from racer_rmappo.exploration_mapping import (
    FREE,UNKNOWN,FrameStamp,MapSnapshot,MapSpec,ObservedVoxelMap,
    _ray_cells_mask,first_unknown_cells_batched,project_depth_rays)
from racer_rmappo.exploration_planning import ObservationPose


CAM=dict(width=12,height=8,fx=8.,fy=8.,cx=5.5,cy=3.5,
    min_depth_m=.2,max_depth_m=10.,render_min_depth_m=.05,
    depth_return_contract='isaac_rtx_positive_inf_miss_v1',
    mount_position_body_m=[.12,-.03,.04],forward_axis_body=[1.,0.,0.],
    up_axis_body=[0.,0.,1.])


def fixture():
    rng=np.random.default_rng(334)
    depths=rng.uniform(.05,13.,size=(4,CAM['height'],CAM['width'])).astype(np.float32)
    depths[:,0,0]=np.inf;depths[:,0,1]=np.nan;depths[:,0,2]=0.;depths[:,0,3]=-np.inf
    positions=np.array([[0.,0.,2.],[1.,-1.,2.5],[-2.,1.,3.],[.5,.5,1.]])
    yaws=np.array([0.,.4,-1.2,math.pi/2])
    quaternions=np.c_[np.cos(yaws/2),np.zeros((4,2)),np.sin(yaws/2)]
    return depths,positions,quaternions


@pytest.mark.parametrize('kind',['distance_to_image_plane','distance_to_camera'])
def test_batched_projection_preserves_each_world_and_ray_order(kind):
    depths,positions,quaternions=fixture()
    starts,ends,hits,worlds=project_depth_rays_batched(
        depths,positions,quaternions,CAM,kind,2)
    starts,ends,hits,worlds=(value.cpu().numpy() for value in (starts,ends,hits,worlds))
    for world in range(4):
        expected=project_depth_rays(depths[world],positions[world],quaternions[world],CAM,kind,2)
        np.testing.assert_allclose(starts[worlds==world],expected[0],rtol=0,atol=2e-15)
        np.testing.assert_allclose(ends[worlds==world],expected[1],rtol=0,atol=3e-15)
        np.testing.assert_array_equal(hits[worlds==world],expected[2])


@pytest.mark.parametrize('kind',['distance_to_image_plane','distance_to_camera'])
def test_batched_depth_update_masks_match_numpy_dda_exactly(kind):
    depths,positions,quaternions=fixture();spec=MapSpec((-6.,-6.,0.),(24,24,10),.5)
    free,occupied,counts=depth_update_masks_batched(
        spec,depths,positions,quaternions,CAM,kind,2,device='cpu')
    for world in range(4):
        starts,ends,hits=project_depth_rays(depths[world],positions[world],quaternions[world],CAM,kind,2)
        expected_free=_ray_cells_mask(spec,starts,ends)
        expected_occupied=np.zeros(spec.shape,dtype=bool)
        indices=np.floor((ends[hits]-spec.origin)/spec.resolution).astype(int)
        inside=np.all((indices>=0)&(indices<spec.shape),axis=1)
        expected_occupied[tuple(indices[inside].T)]=True
        expected_free&=~expected_occupied
        np.testing.assert_array_equal(free[world],expected_free)
        np.testing.assert_array_equal(occupied[world],expected_occupied)
        assert counts[world]==len(ends)


def test_batched_dda_handles_cross_world_empty_and_clipped_rays():
    spec=MapSpec((0.,0.,0.),(4,4,4),1.)
    starts=np.array([[-3.,.5,.5],[-3.,-1.,.5],[.5,.5,.5]])
    ends=np.array([[9.,.5,.5],[9.,-1.,.5],[.5,.5,.5]])
    worlds=np.array([0,1,1])
    result=ray_cells_mask_batched(spec,starts,ends,worlds,2)
    expected=np.zeros((2,*spec.shape),bool)
    expected[0,:,0,0]=True;expected[1,0,0,0]=True
    np.testing.assert_array_equal(result.cpu(),expected)


def test_projected_masks_preserve_map_update_and_reset_contract():
    depths,positions,quaternions=fixture();spec=MapSpec((-6.,-6.,0.),(24,24,10),.5)
    free,occupied,counts=depth_update_masks_batched(spec,depths,positions,
        quaternions,CAM,'distance_to_image_plane',2,device='cpu')
    for world in range(4):
        a=ObservedVoxelMap(spec,'episode');b=ObservedVoxelMap(spec,'episode')
        stamp=FrameStamp('episode',f'drone_{world}',0,1.)
        expected=a.fuse(depths[world],positions[world],quaternions[world],CAM,
            stamp,'distance_to_image_plane',2)
        actual=b.fuse_update_masks(free[world],occupied[world],counts[world],stamp)
        assert actual==expected
        np.testing.assert_array_equal(b.log_odds,a.log_odds)
        np.testing.assert_array_equal(b.sensor_seen,a.sensor_seen)
        np.testing.assert_array_equal(b.snapshot().state,a.snapshot().state)
        assert b._watermarks==a._watermarks
        assert not b.fuse_update_masks(free[world],occupied[world],counts[world],stamp).accepted
        b.reset('fresh')
        assert not b.sensor_seen.any() and not b._watermarks and b.revision==0


def test_many_virtual_views_match_numpy_first_unknown_cells():
    rng=np.random.default_rng(73);spec=MapSpec((-6.,-6.,0.),(24,24,10),.5)
    state=rng.choice([UNKNOWN,FREE,1],size=spec.shape,p=[.35,.6,.05]).astype(np.int8)
    snap=MapSnapshot(spec,'episode',4,1.,state,state!=UNKNOWN,np.zeros(spec.shape,bool))
    poses=[ObservationPose(str(i),(float(x),float(y),2.25),yaw,1.,'test',(0,0,0))
        for i,(x,y,yaw) in enumerate([(-2,-1,0.),(0,0,.7),(2,1,-2.),(-1,2,1.5)])]
    actual=first_unknown_cells_many_torch(snap,poses,CAM,2,device='cpu')
    depth=np.full((CAM['height'],CAM['width']),CAM['max_depth_m'],np.float32)
    for pose,cells in zip(poses,actual):
        q=(math.cos(pose.yaw_rad/2),0.,0.,math.sin(pose.yaw_rad/2))
        starts,ends,_=project_depth_rays(depth,pose.position_m,q,CAM,'distance_to_image_plane',2)
        assert cells==first_unknown_cells_batched(spec,state,starts,ends)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_depth_masks_equal_cpu():
    depths,positions,quaternions=fixture();spec=MapSpec((-6.,-6.,0.),(24,24,10),.5)
    cpu=depth_update_masks_batched(spec,depths,positions,quaternions,CAM,
        'distance_to_image_plane',2,device='cpu')
    cuda=depth_update_masks_batched(spec,depths,positions,quaternions,CAM,
        'distance_to_image_plane',2,device='cuda')
    for a,b in zip(cpu,cuda):np.testing.assert_array_equal(a,b)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_virtual_view_gain_equals_cpu():
    rng=np.random.default_rng(4);spec=MapSpec((-6.,-6.,0.),(24,24,10),.5)
    state=rng.choice([UNKNOWN,FREE,1],size=spec.shape,p=[.4,.55,.05]).astype(np.int8)
    snap=MapSnapshot(spec,'episode',4,1.,state,state!=UNKNOWN,np.zeros(spec.shape,bool))
    poses=[ObservationPose(str(i),(float(i%4)-2.,float(i//4)-1.,2.25),i*.31,1.,'test',(0,0,0)) for i in range(12)]
    assert first_unknown_cells_many_torch(snap,poses,CAM,2,'cuda')==first_unknown_cells_many_torch(snap,poses,CAM,2,'cpu')
