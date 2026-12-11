from pathlib import Path

import pytest
import torch
import yaml

from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, FREE, OCCUPIED
from racer_rmappo.batched_raycast_depth import pinhole_rays_body
from racer_rmappo.velocity_exploration_contract import resize_pinhole_intrinsics


def camera():
    source=Path(__file__).resolve().parents[2]/'configs/isaac_single.yaml'
    return resize_pinhole_intrinsics(yaml.safe_load(source.read_text())['camera'],80,48)


def fuse_floor(epsilon):
    cam=camera()
    mapper=GpuObservedSwarmMap(1,1,cam,size_m=(30.,30.,5.),responsibility_grid=(1,1),
                              pixel_stride=1,hit_surface_epsilon_m=epsilon,device='cpu')
    rays=pinhole_rays_body(cam,device='cpu')
    axial=rays@torch.tensor(cam['forward_axis_body'],dtype=torch.float32)
    radial=1.5/(-rays[:,2])
    depth=torch.where((rays[:,2]<0)&(radial*axial<=10),radial*axial,
                      torch.full_like(radial,float('inf'))).reshape(1,1,48,80)
    for _ in range(3):
        mapper.fuse(depth,torch.tensor([[[0.,0.,1.5]]]),torch.tensor([[[1.,0.,0.,0.]]]))
    return mapper


def test_floor_surface_does_not_occupy_physical_air_above_the_map_lower_boundary():
    legacy=fuse_floor(0.)
    corrected=fuse_floor(.0001)
    assert (legacy.state[0,0]==OCCUPIED).any()  # reproduce old classification
    assert not (corrected.state==OCCUPIED).any()  # scene contains only floor z<=0
    assert (corrected.state[0,0]==FREE).sum()>(legacy.state[0,0]==FREE).sum()
    assert corrected.origin_xyz[2]==0 and corrected.shape_zyx[0]==10  # denominator unchanged


def test_opt_in_preserves_legacy_mapping_when_omitted():
    cam=camera()
    mapper=GpuObservedSwarmMap(1,1,cam,size_m=(4.,4.,2.),responsibility_grid=(1,1),device='cpu')
    assert mapper.hit_surface_epsilon_m==0.
    points=torch.tensor([[[0.,0.,0.],[0.,0.,-.0001],[0.,0.,.5]]])
    _,inside=mapper._linear_cells(points)
    assert inside.tolist()==[[True,False,True]]


def test_surface_inside_convention_still_marks_a_real_wall_inside_the_map():
    cam=camera()
    mapper=GpuObservedSwarmMap(1,1,cam,size_m=(6.,6.,3.),responsibility_grid=(1,1),
        pixel_stride=1,hit_surface_epsilon_m=.0001,device='cpu')
    # Front-facing wall x=1, with camera mounted at body x=0.25.
    depth=torch.full((1,1,48,80),.75)
    mapper.fuse(depth,torch.tensor([[[0.,0.,1.5]]]),torch.tensor([[[1.,0.,0.,0.]]]))
    occupied=torch.nonzero(mapper.state[0]==OCCUPIED)
    assert occupied.numel()>0
    assert (occupied[:,2]==8).all()  # solid-side voxel [1,1.5)
    assert (mapper.state==FREE).any()


@pytest.mark.parametrize('epsilon',[-.0001,float('nan'),.01])
def test_surface_epsilon_cannot_move_hits_a_significant_fraction_of_a_voxel(epsilon):
    with pytest.raises(ValueError,match='hit_surface_epsilon'):
        GpuObservedSwarmMap(1,1,camera(),hit_surface_epsilon_m=epsilon,device='cpu')
