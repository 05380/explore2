"""Exploration safety/provenance contracts; no Isaac/scene truth needed."""
from dataclasses import replace
import math
import numpy as np
import pytest

from racer_rmappo.exploration_mapping import (
    MapSpec, MapSnapshot, ObservedVoxelMap, FrameStamp, UNKNOWN, FREE, OCCUPIED,
    project_depth, ray_cells, validate_classification_config,
)
from racer_rmappo.exploration_planning import (astar,build_planning_workspace,
    clearance_mask,generate_candidates,frontier_in_camera_view)

CAM = dict(width=3, height=3, fx=2., fy=2., cx=1., cy=1.,
           min_depth_m=.2, max_depth_m=8., mount_position_body_m=[0.,0.,0.],
           forward_axis_body=[1.,0.,0.], up_axis_body=[0.,0.,1.])


def measurement(depth=2.2):
    d = np.full((3,3), np.nan)
    d[1,1] = depth
    return d


def stamp(seq=0, episode="one", drone="a", time=None):
    return FrameStamp(episode, drone, seq, float(seq) if time is None else time)


def test_occlusion_invalid_pixels_and_duplicate_credit():
    m = ObservedVoxelMap(MapSpec((-1.,-2.,-2.), (16,8,8), .5), "one")
    d = measurement()
    first = m.fuse(d, [0,0,0], [1,0,0,0], CAM, stamp(), stride=1)
    s = m.snapshot()
    assert first.new_sensor_voxels > 0 and first.valid_rays == 1
    assert s.state[s.spec.index([1,0,0])] == FREE
    assert s.state[s.spec.index([2.2,0,0])] == OCCUPIED
    assert s.state[s.spec.index([3,0,0])] == UNKNOWN
    assert s.state[s.spec.index([1,1,0])] == UNKNOWN
    again = m.fuse(d, [0,0,0], [1,0,0,0], CAM, stamp(), stride=1)
    assert not again.accepted and again.new_sensor_voxels == 0
    fresh = m.fuse(d, [0,0,0], [1,0,0,0], CAM, stamp(1), stride=1)
    assert fresh.accepted and fresh.new_sensor_voxels == 0
    assert not s.state.flags.writeable


@pytest.mark.parametrize("value", [0., float("nan"), float("inf"), -.1, .1, 9.])
def test_invalid_or_out_of_range_depth_never_carves_free(value):
    m = ObservedVoxelMap(MapSpec((-2.,-2.,-2.), (16,8,8), .5), "one")
    r = m.fuse(np.full((3,3), value), [0,0,0], [1,0,0,0], CAM, stamp(), stride=1)
    assert r.valid_rays == 0 and r.new_sensor_voxels == 0
    assert np.all(m.snapshot().state == UNKNOWN)


def test_full_body_rotation_and_camera_mount():
    cam = dict(CAM, mount_position_body_m=[.25,0,0])
    # Yaw +90 degrees rotates camera forward into world +Y.
    _, ends = project_depth(measurement(), [1,2,3], [math.sqrt(.5),0,0,math.sqrt(.5)], cam, "distance_to_image_plane", 1)
    np.testing.assert_allclose(ends[0], [1, 4.45, 3], atol=1e-7)
    # Pitch +90 rotates body +X into world -Z (not a yaw-only approximation).
    _, ends = project_depth(measurement(), [1,2,3], [math.sqrt(.5),0,math.sqrt(.5),0], cam, "distance_to_image_plane", 1)
    np.testing.assert_allclose(ends[0], [1,2,.55], atol=1e-7)


def test_axial_and_radial_projection_agree_for_same_surface():
    axial = np.full((3,3), 2.)
    v, u = np.mgrid[:3,:3]
    radial = axial*np.sqrt(1+((u-1)/2)**2+((v-1)/2)**2)
    a = project_depth(axial,[0,0,0],[1,0,0,0],CAM,"distance_to_image_plane",1)[1]
    b = project_depth(radial,[0,0,0],[1,0,0,0],CAM,"distance_to_camera",1)[1]
    np.testing.assert_allclose(a,b)
    assert np.allclose(a[:,0],2.)
    assert a[0,1] > 0 and a[0,2] > 0  # image left/up => body left/up


def test_episode_time_and_source_isolation():
    m = ObservedVoxelMap(MapSpec((-1.,-2.,-2.),(16,8,8),.5),"one")
    args = (measurement(), [0,0,0], [1,0,0,0], CAM)
    m.fuse(*args,stamp(2),stride=1)
    assert not m.fuse(*args,stamp(3,time=1),stride=1).accepted
    assert m.fuse(*args,stamp(0,drone="b",time=0),stride=1).accepted
    assert m.snapshot().time_s == 2
    with pytest.raises(ValueError,match="episode"):
        m.fuse(*args,stamp(3,episode="old"),stride=1)
    m.reset("two")
    assert not m.snapshot().sensor_seen.any()
    assert m.fuse(*args,stamp(0,episode="two"),stride=1).accepted


def test_launch_prior_separate_from_measurements_and_not_invincible():
    m = ObservedVoxelMap(MapSpec((-1.,-2.,-2.),(16,8,8),.5),"one")
    m.add_surveyed_launch_box([-1,-1,-1],[3,1,1])
    assert m.snapshot().trusted_launch.any() and not m.snapshot().sensor_seen.any()
    r=m.fuse(measurement(),[0,0,0],[1,0,0,0],CAM,stamp(),stride=1)
    assert r.new_sensor_voxels == 0
    assert m.snapshot().state[m.spec.index([2.2,0,0])] == OCCUPIED
    with pytest.raises(ValueError):
        m.add_surveyed_launch_box([-1,-1,-1],[3,1,1])


def test_margin_hysteresis_retains_classification_through_ambiguous_log_odds():
    config=dict(version='margin_hysteresis_v1',free_enter_log_odds=-.2,
        occupied_enter_log_odds=.6,occupied_to_free_log_odds=-.8,
        free_to_occupied_log_odds=1.2)
    m=ObservedVoxelMap(MapSpec((-1.,-2.,-2.),(16,8,8),.5),'one',config)
    cell=m.spec.index([2.2,0,0])
    m.fuse(measurement(2.2),[0,0,0],[1,0,0,0],CAM,stamp(),stride=1)
    assert m.snapshot().state[cell] == OCCUPIED
    for sequence in range(1,5):
        m.fuse(measurement(3.2),[0,0,0],[1,0,0,0],CAM,stamp(sequence),stride=1)
        assert m.snapshot().state[cell] == OCCUPIED
    m.fuse(measurement(3.2),[0,0,0],[1,0,0,0],CAM,stamp(5),stride=1)
    assert m.snapshot().state[cell] == FREE
    m.fuse(measurement(2.2),[0,0,0],[1,0,0,0],CAM,stamp(6),stride=1)
    assert m.snapshot().state[cell] == FREE
    m.fuse(measurement(2.2),[0,0,0],[1,0,0,0],CAM,stamp(7),stride=1)
    assert m.snapshot().state[cell] == FREE
    m.fuse(measurement(2.2),[0,0,0],[1,0,0,0],CAM,stamp(8),stride=1)
    assert m.snapshot().state[cell] == OCCUPIED
    m.reset('two')
    assert np.all(m.snapshot().state == UNKNOWN)


@pytest.mark.parametrize('config',[{}, {'version':'bad'},
    {'version':'log_odds_thresholds_v1','extra':1},
    {'version':'margin_hysteresis_v1','free_enter_log_odds':-.2,
     'occupied_enter_log_odds':.6,'occupied_to_free_log_odds':-.1,
     'free_to_occupied_log_odds':1.2}])
def test_classification_config_rejects_unknown_or_non_hysteretic_contract(config):
    with pytest.raises(ValueError):validate_classification_config(config)


def test_ray_clipping_and_near_blind_zone():
    spec=MapSpec((0.,0.,0.),(4,4,4),1.)
    assert ray_cells(spec,[-3,.5,.5],[9,.5,.5]) == [(i,0,0) for i in range(4)]
    assert ray_cells(spec,[-3,-1,.5],[9,-1,.5]) == []
    cam=dict(CAM,min_depth_m=1.2)
    m=ObservedVoxelMap(spec,"one")
    m.fuse(measurement(2.2),[0,.5,.5],[1,0,0,0],cam,stamp(),stride=1)
    assert m.snapshot().state[0,0,0] == UNKNOWN
    assert m.snapshot().state[1,0,0] == FREE


def snapshot(state, resolution=1.):
    state=np.asarray(state,dtype=np.int8)
    return MapSnapshot(MapSpec((0.,0.,0.),state.shape,resolution),"one",1,0.,state,state!=UNKNOWN,np.zeros_like(state,dtype=bool))


def test_astar_routes_around_obstacle_and_rejects_unknown_shortcut():
    state=np.full((9,9,3),FREE)
    state[4,:7,:]=OCCUPIED
    s=snapshot(state)
    route=astar(s,[1.5,2.5,1.5],[7.5,2.5,1.5],0.)
    assert route.status == "OK" and max(p[1] for p in route.points)>=7.5
    assert all(s.state[s.spec.index(p)]==FREE for p in route.points)
    state[4,7:,:]=UNKNOWN
    assert astar(snapshot(state),[1.5,2.5,1.5],[7.5,2.5,1.5],0.).status == "NO_PATH"


def test_clearance_blocks_unknown_and_map_edges_and_diagonal_corner():
    state=np.full((7,7,7),FREE)
    state[3,3,3]=UNKNOWN
    s=snapshot(state)
    safe=clearance_mask(s,.5)
    assert not safe[2,2,2] and not safe[0,3,3] and safe[1,1,1]
    state=np.full((3,3,1),UNKNOWN)
    state[0,0,0]=state[1,1,0]=FREE
    assert astar(snapshot(state),[.5,.5,.5],[1.5,1.5,.5],0.).status == "NO_PATH"


def test_candidates_safe_routes_masks_stable_ids_and_frozen_batch():
    state=np.full((16,16,8),UNKNOWN)
    state[2:14,2:14,1:7]=FREE
    s=snapshot(state,.5)
    start=[4.25,4.25,2.25]
    batch=generate_candidates(s,start,camera=CAM,slots=32,standoff_m=1.5)
    safe=clearance_mask(s,.5)
    actual=[p for p in batch.slots if p]
    assert 0<len(actual)<=32 and len(batch.action_mask)==34
    assert len({p.candidate_id for p in actual})==len(actual)
    for p in actual:
        assert safe[s.spec.index(p.position_m)]
        if p.source == "frontier_view":
            assert frontier_in_camera_view(p.position_m,p.yaw_rad,s.spec.center(p.frontier_index),CAM)
        assert astar(s,start,p.position_m,.5).status=="OK"
    assert not batch.action_mask[32] and batch.resolve(33,batch.batch_id)=="WAIT"
    with pytest.raises(ValueError,match="stale"):
        batch.resolve(0,"old")
    with pytest.raises(ValueError,match="masked"):
        batch.resolve(32,batch.batch_id)
    next_batch=generate_candidates(s,start,camera=CAM,batch_sequence=1,slots=32,continue_valid=True)
    assert next_batch.slots==batch.slots
    assert next_batch.resolve(32,next_batch.batch_id)=="CONTINUE"
    assert next_batch.batch_id!=batch.batch_id


def test_reused_planning_workspace_preserves_candidates_and_rejects_stale_map():
    state=np.full((16,16,8),UNKNOWN)
    state[2:14,2:14,1:7]=FREE
    s=snapshot(state,.5);start=[4.25,4.25,2.25]
    expected=generate_candidates(s,start,camera=CAM,slots=32,standoff_m=1.5)
    workspace=build_planning_workspace(s,start,.5)
    actual=generate_candidates(s,start,camera=CAM,slots=32,standoff_m=1.5,
        workspace=workspace)
    assert actual==expected
    with pytest.raises(ValueError,match='stale'):
        generate_candidates(replace(s,revision=s.revision+1),start,camera=CAM,
            slots=32,standoff_m=1.5,workspace=workspace)


def test_empty_map_has_only_wait_not_fake_success():
    s=snapshot(np.full((8,8,8),UNKNOWN))
    batch=generate_candidates(s,[3.5,3.5,3.5],camera=CAM,slots=64)
    assert len(batch.action_mask)==66 and sum(batch.action_mask)==1
    assert batch.resolve(65,batch.batch_id)=="WAIT"


def test_far_frontier_retains_connected_route_nodes():
    state=np.full((40,9,7),OCCUPIED)
    state[1:38,1:8,1:6]=FREE
    state[38,:,:]=UNKNOWN
    s=snapshot(state,.5)
    batch=generate_candidates(s,[2.25,2.25,1.75],camera=CAM,slots=64,local_route_m=3.)
    route_nodes=[p for p in batch.slots if p and p.source=="route_node"]
    assert route_nodes and all(p.path_length_m<=3. for p in route_nodes)


def test_invalid_frame_does_not_consume_sequence():
    m=ObservedVoxelMap(MapSpec((-1.,-2.,-2.),(16,8,8),.5),"one")
    with pytest.raises(ValueError,match="quaternion"):
        m.fuse(measurement(),[0,0,0],[0,0,0,0],CAM,stamp(),stride=1)
    assert m.fuse(measurement(),[0,0,0],[1,0,0,0],CAM,stamp(),stride=1).accepted


def test_fixed_camera_cannot_observe_outside_frustum_or_inside_blind_zone():
    cam=dict(CAM, width=640,height=360,fx=577.296,fy=570.840,cx=319.5,cy=179.5,
             min_depth_m=.9,max_depth_m=20.,mount_position_body_m=[.25,0,0])
    assert frontier_in_camera_view([0,0,0],0,[2,0,0],cam)
    assert not frontier_in_camera_view([0,0,0],0,[.5,0,0],cam)
    assert not frontier_in_camera_view([0,0,0],0,[2,0,1],cam)
    assert not frontier_in_camera_view([0,0,0],0,[2,2,0],cam)
    assert not frontier_in_camera_view([0,0,0],0,[-2,0,0],cam)
    assert frontier_in_camera_view([0,0,0],math.pi/2,[0,2,0],cam)
