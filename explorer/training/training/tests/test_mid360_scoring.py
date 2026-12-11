"""Occlusion, periodic azimuth, label accounting and versioned training inputs."""
from copy import deepcopy
import math

import pytest
import torch

from test_mid360 import config, make_map, training_backend_fixture
from racer_rmappo.lidar_map_visibility import LidarMapVisibility, unique_key_count
from racer_rmappo.model import AzimuthCircularConv2d, DepthEncoder
from racer_rmappo.mid360_contract import require_sensor_compatibility, validate_mid360


def line_scorer():
    mapper=make_map(1)
    scorer=LidarMapVisibility(mapper,config()['perception']['map_ray_scoring'])
    scorer.rays=torch.tensor([[1.,0.,0.]])
    scorer.mount=torch.zeros(3)
    return mapper,scorer


def score(scorer,x=0.):
    return scorer.first_unknown_keys(torch.tensor([[x,.25,2.25]]),
        torch.tensor([[1.,0.,0.,0.]]),torch.tensor([0]))


def test_ray_stops_at_wall_unknown_and_map_boundary_without_mutating_map():
    m,s=line_scorer()
    m.state.fill_(0)
    m.state[:,:,:,24:]=-1
    m.state[:,:,:,23]=1
    before=m.state.clone()
    assert (score(s)==-1).all()  # Unknown volume behind wall is not visible.
    torch.testing.assert_close(m.state,before)
    m.state[:,:,:,23]=0
    keys=score(s)
    assert keys.item() % 40 == 24  # Exactly first unknown cell, not cells behind it.
    assert unique_key_count(keys).item() == 1
    m.state.fill_(0)
    assert (score(s)==-1).all()
    m.state.fill_(-1)
    assert (score(s,x=-11.)==-1).all()  # Starting outside cannot see into clipped map.


def test_visible_unknown_is_deduplicated_and_never_recredits_known_free_voxels():
    m,s=line_scorer()
    s.rays=s.rays.expand(4,3)
    m.state.fill_(0);m.state[:,:,:,24:]=-1
    keys=score(s)
    assert unique_key_count(keys).item()==1
    m.seen_free_voxels.flatten()[keys[0,0]]=True
    assert (score(s)==-1).all()


def test_chunked_visibility_matches_single_batch_and_limits_intermediate_size():
    m,s=line_scorer()
    s.rays=torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.]])
    m.state.fill_(0);m.state[:,:,:,25:]=-1
    poses=torch.tensor([[0.,.25,2.25]]).expand(11,3)
    q=torch.tensor([[1.,0.,0.,0.]]).expand(11,4);w=torch.zeros(11,dtype=torch.long)
    s.pose_batch_size=20
    expected=s.first_unknown_keys(poses,q,w)
    original=m._linear_cells; sizes=[]
    def capture(points):
        sizes.append(points.shape[0]);return original(points)
    m._linear_cells=capture
    s.pose_batch_size=3
    actual=s.first_unknown_keys(poses,q,w)
    torch.testing.assert_close(actual,expected)
    assert max(sizes)==3 and len(sizes)==4


def test_dense_rays_detect_a_narrow_frontier_missed_by_old_7_by_3_grid():
    m=make_map(1);settings=config()['perception']['map_ray_scoring']
    dense=LidarMapVisibility(m,settings)
    coarse=LidarMapVisibility(m,dict(settings,rays_horizontal=7,rays_vertical=3))
    pos=torch.tensor([[.25,.25,1.75]]);q=torch.tensor([[1.,0.,0.,0.]]);w=torch.tensor([0])
    start=pos[0]+dense.mount
    coarse_cells,inside=m._linear_cells(start+coarse.rays[:,None]*coarse.distances[None,:,None])
    coarse_visited=set(coarse_cells[inside].tolist())
    candidates,inside=m._linear_cells(start+dense.rays*4.)
    candidate=next(int(k) for k in candidates[inside] if int(k) not in coarse_visited)
    m.state.fill_(0);m.state.flatten()[candidate]=-1
    assert dense.fraction(pos,q,w).item()>0
    assert coarse.fraction(pos,q,w).item()==0


def test_half_meter_candidates_recover_safe_voxel_without_relaxing_safety():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    b,lidar,s=training_backend_fixture();m=b.mapper
    m.state.fill_(-1);m.state[:,3:6,20:23,20:23]=0;m.region_ids.fill_(0)
    s[0,0,:3]=torch.tensor([.75,.75,2.25]);s[0,1,:3]=torch.tensor([-5.,-5.,2.25])
    t=StudentPoseTeacher(b).reference
    args=(s[0,:1,:3],s,torch.tensor([0]),torch.tensor([0]),torch.tensor([0]))
    t.cfg['position_stride_m']=1.
    _,coarse=t._candidate_positions(*args)
    t.cfg['position_stride_m']=.5
    candidates,dense=t._candidate_positions(*args)
    assert not coarse.any() and dense.any()
    selected=candidates[0,dense[0]]
    assert t._geometry_safe(selected,s,torch.zeros(len(selected),dtype=torch.long),
                            torch.zeros(len(selected),dtype=torch.long)).all()
    lidar.close()


def test_dense_teacher_and_reward_share_optics_and_unique_gain():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    b,lidar,s=training_backend_fixture()
    t=StudentPoseTeacher(b).reference
    reward=b.observations.lidar_visibility
    assert len(t.rays)>21
    torch.testing.assert_close(t.rays,reward.rays)
    b.mapper.state.fill_(0)
    b.mapper.state[:,:,:,25:]=-1
    # Put both agents at the same fixture pose; this test checks scoring, not safety selection.
    s[:,:,:3]=torch.tensor([0.,.25,2.25])
    b.mapper.region_ids.fill_(0)
    gain=t.gain(s[:,:,:3],torch.zeros(1,2),torch.zeros(1,2,dtype=torch.long),torch.zeros(1,2,dtype=torch.long))
    fraction=reward.fraction(s[:,:,:3].reshape(-1,3),s[:,:,3:7].reshape(-1,4),torch.zeros(2,dtype=torch.long))
    torch.testing.assert_close(gain.flatten()/len(t.rays),fraction)
    assert (fraction>0).all() and (fraction<=1).all()
    lidar.close()


def test_visibility_reward_uses_occluded_score_instead_of_local_unknown_fraction():
    b,lidar,s=training_backend_fixture()
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    # Keep local cube unknown-rich, but deliberately aim scoring rays into a wall.
    m=b.mapper;m.state.fill_(-1);m.state[:,:,:,18:23]=0;m.state[:,:,:,23]=1
    ray=b.observations.lidar_visibility
    ray.rays=torch.tensor([[1.,0.,0.]]);ray.mount=torch.zeros(3)
    obs,_,potential,metrics=b._build(s)
    assert (obs['task'][...,-1]>0).all()  # Local unknown ratio is still a task feature.
    assert not potential.visible_unknown_fraction.any()
    assert not metrics['visibility_score'].any()
    m.state[:,:,:,23]=0
    _,_,potential,_=b._build(s)
    assert (potential.visible_unknown_fraction>0).all()
    lidar.close()


def test_circular_convolution_connects_azimuth_seam_but_not_elevation_edges():
    conv=AzimuthCircularConv2d(1,1,3,padding=1,bias=False)
    with torch.no_grad():conv.weight.fill_(1.)
    x=torch.zeros(1,1,5,8);x[0,0,2,-1]=1
    assert conv(x)[0,0,2,0]==1
    x.zero_();x[0,0,-1,4]=1
    assert conv(x)[0,0,0,4]==0
    shift=torch.roll(x,3,-1)
    torch.testing.assert_close(conv(shift),torch.roll(conv(x),3,-1))


def test_all_lidar_conv_layers_wrap_and_camera_encoder_stays_legacy():
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    actor=make_velocity_actor(config())
    convs=[v for v in actor.depth_encoder.modules() if isinstance(v,torch.nn.Conv2d)]
    assert len(convs)==3 and all(isinstance(v,AzimuthCircularConv2d) for v in convs)
    old=DepthEncoder(4)
    assert not any(isinstance(v,AzimuthCircularConv2d) for v in old.modules())


def test_lidar_checkpoint_rejects_old_encoder_even_with_identical_tensor_shapes():
    c=config();old=deepcopy(c)
    old['observation']['range_encoder_version']='zero_padding_v1'
    with pytest.raises(ValueError,match='range_encoder_version'):
        require_sensor_compatibility(old,c)


@pytest.mark.parametrize('field,value',[('ray_step_m',.5),('pose_batch_size',0),('rays_horizontal',7)])
def test_scoring_contract_rejects_mismatched_or_unbounded_settings(field,value):
    c=config();c['perception']['map_ray_scoring'][field]=value
    with pytest.raises(ValueError):validate_mid360(c)


def test_label_rates_use_decision_opportunities_and_explain_missing_labels():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    b,lidar,s=training_backend_fixture()
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    obs,*_=b._build(s);t=StudentPoseTeacher(b);before=t.diagnostic_snapshot()
    t.labels(obs)  # No scan yet.
    assert t.diagnostics_since(before)['teacher/pose_sensor_pending_fraction']==1
    obs['goal_due'].fill_(False)
    for _ in range(49):t.labels(obs)
    assert t.diagnostics_since(before)['teacher/pose_opportunities']==2
    obs['goal_due'].fill_(True);b.history.ready.fill_(True)
    t.labels(obs)  # Empty observed map, hence no safe motion target.
    report=t.diagnostics_since(before)
    assert report['teacher/pose_sensor_pending_fraction']==.5
    assert report['teacher/pose_no_motion_fraction']==.5
    assert report['teacher/agent_0/pose_opportunities']==2
    t.reset_indices([0])
    assert t.diagnostics_since(before)==report
    lidar.close()


def test_out_of_range_teacher_pose_is_masked_as_whole_not_partial_axes():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    b,lidar,s=training_backend_fixture();b.history.ready.fill_(True)
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    obs,*_=b._build(s);t=StudentPoseTeacher(b)
    t.reference.update=lambda *args,**kwargs:None
    t.reference.kind.fill_(1);t.reference.valid.fill_(True);t.reference.initialized.fill_(True)
    t.reference.positions.copy_(s[...,:3]);t.reference.positions[0,0,0]+=30
    before=t.diagnostic_snapshot();labels=t.labels(obs)
    assert not labels['teacher_pose_mask'][0,0].any()
    assert labels['teacher_pose_mask'][0,1].all()
    report=t.diagnostics_since(before)
    assert report['teacher/agent_0/pose_unrepresentable_fraction']==1
    assert report['teacher/agent_1/pose_valid_xyz_fraction']==1
    lidar.close()
