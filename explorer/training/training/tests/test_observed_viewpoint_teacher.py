from types import SimpleNamespace

import numpy as np
import pytest
import torch

from racer_rmappo.observed_viewpoint_teacher import (
    ObservedViewpointTeacher, ViewpointGoal, normalize_teacher_command, route_search, visibility_gain,
)
from racer_rmappo.velocity_isaac_backend import scale_velocity_action


def fixture(known=True):
    size, resolution = 40, .5
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    free = ((xx-19.5)**2+(yy-19.5)**2) < 12**2
    state = torch.full((2, 10, size, size), -1, dtype=torch.int8)
    if known:
        state[:, :, free] = 0
    regions = np.where(xx < 20, 0, 1).astype(np.int16)
    mapper = SimpleNamespace(worlds=2, agents=2, device=torch.device('cpu'), resolution=resolution,
        origin_xyz=torch.tensor([-10., -10., 0.]), region_ids=torch.tensor(regions)[None].expand(10,-1,-1),
        state=state, seen_columns=(state != -1).any(1), map_epoch=torch.zeros(2, dtype=torch.long),
        shape_zyx=state.shape[1:], far=10.)
    vehicle = dict(dimensions_m=[.4,.5,.25], obstacle_surface_clearance_m=1., inter_drone_surface_clearance_m=1.,
        cruise_speed_mps=1.5, max_speed_mps=2., max_reverse_speed_mps=.3, max_lateral_speed_mps=.5,
        max_vertical_speed_mps=.5, max_yaw_rate_rps=1., max_acceleration_mps2=2.)
    camera = dict(width=80, height=45, fx=72., fy=72., cx=39.5, cy=22., min_depth_m=.2, max_depth_m=10.)
    teacher = ObservedViewpointTeacher(mapper, vehicle, camera, settings=dict(initial_scan_seconds=.1))
    states = torch.zeros(2,2,13);states[...,3]=1.;states[...,2]=1.5
    states[:,0,:2]=torch.tensor([-2.,-2.]);states[:,1,:2]=torch.tensor([2.,2.])
    active = torch.tensor([[0,1],[0,1]])
    return mapper, teacher, states, active


def test_routes_do_not_cut_corners_or_enter_unknown():
    safe=np.ones((5,5),bool);safe[1,2]=safe[2,1]=False
    parents, distances=route_search(safe,(1,1),.5)
    assert parents[(2,2)] != (1,1)
    assert distances[(2,2)] > np.sqrt(2)*.5
    safe[1,1]=False
    assert not route_search(safe,(1,1),.5)[0]


def test_known_wall_blocks_information_behind_it_and_unknown_is_not_transparent():
    occupied=np.zeros((11,24),bool);seen=np.ones_like(occupied);seen[:,12:]=False
    occupied[:,10]=True;regions=np.zeros_like(occupied,dtype=int)
    camera=dict(width=3,cx=1.,fx=10.,min_depth_m=.2,max_depth_m=10.)
    args=(np.array([[2.5,2.5]]),np.zeros(1),occupied,seen,regions,0,np.zeros(2),.5,camera)
    assert visibility_gain(*args)[0]==0
    occupied[:]=False
    gain=visibility_gain(*args)[0]
    assert 0 < gain <= 13  # only the first unknown cell of each of 13 rays


def test_selected_viewpoint_and_entire_route_are_in_inflated_known_free_space():
    mapper, teacher, states, active=fixture()
    teacher.act(states,active,0)
    target=teacher.act(states,active,2)
    assert target['selected_goals'] > 0
    for world in range(2):
        for agent in range(2):
            goal=teacher.goals[world][agent]
            assert goal is not None and goal.expected_new_columns>=3
            y,x=teacher._cell(goal.position[:2])
            assert teacher.planes[0][world,y,x]
            assert teacher.region_xy[y,x] == active[world,agent]
            for a,b in zip(goal.route_xy[:-1],goal.route_xy[1:]):
                assert teacher._line_safe(world,a,b,teacher.planes[0])
    assert torch.all(mapper.state[:,:,0] == -1)  # teacher never fabricates free map


def test_no_observed_route_only_labels_scanning_and_not_zero_translation():
    _,teacher,states,active=fixture(known=False)
    teacher.act(states,active,0)
    target=teacher.act(states,active,2)
    assert not target['mask'][...,:3].any()
    assert target['mask'][...,3].all()
    assert not target['selected_goals']


def test_reset_of_one_world_does_not_clear_another_world_goal_or_ledger():
    mapper,teacher,states,active=fixture()
    teacher.act(states,active,0);teacher.act(states,active,2)
    preserved=teacher.goals[1][0]
    teacher.completed[1][0].add((999,999,0))
    mapper.map_epoch[0]+=1;mapper.state[0]=-1;mapper.seen_columns[0]=False
    teacher.act(states,active,3)
    assert teacher.goals[0] == [None,None]
    assert teacher.goals[1][0] is preserved
    assert (999,999,0) in teacher.completed[1][0]


def test_arrival_requires_stable_pose_and_actual_information_and_is_paid_once():
    _,teacher,states,active=fixture()
    teacher.act(states,active,0)
    teacher.next_plan[:]=1000
    point=states[0,0,:3].numpy().copy()
    goal=ViewpointGoal((16,16,0),point,0.,10,point[None,:2].copy(),1,0)
    teacher.goals[0][0]=goal
    info=dict(position_local=states[...,:3].clone(),orientation_wxyz=states[...,3:7].clone(),
        assigned_new_columns=torch.zeros(2,2),terminated=torch.zeros(2,dtype=torch.bool),
        truncated=torch.zeros(2,dtype=torch.bool))
    total=0
    for step in range(2,10):
        teacher.act(states,active,step)
        info['assigned_new_columns'].zero_()
        if step==2:info['assigned_new_columns'][0,0]=4
        reward,parts=teacher.transition(info)
        total+=float(parts['teacher_arrival'].sum())
        assert torch.isfinite(reward).all()
    assert total == teacher.cfg['arrival_reward']
    assert goal.key in teacher.completed[0][0]


def test_normalized_labels_reproduce_the_asymmetric_physical_commands():
    _,teacher,_,_=fixture()
    command=np.array([[.8,.2,-.2,.8],[-.1,-.2,.1,-.7]],np.float32)
    action=normalize_teacher_command(command,teacher.vehicle)
    np.testing.assert_allclose(scale_velocity_action(torch.tensor(action),teacher.vehicle).numpy(),command,atol=1.e-7)


def test_shortcuts_cannot_cut_inside_the_waiting_peers_safety_margin():
    _,teacher,_,_=fixture()
    peers=np.array([[0.,0.]])
    assert not teacher._peer_segment_safe(np.array([-3.,0.]),np.array([3.,0.]),peers)
    assert teacher._peer_segment_safe(np.array([-3.,-2.]),np.array([3.,-2.]),peers)


def test_safe_measured_position_can_escape_an_overconservative_peer_grid_cell():
    _,teacher,_,_=fixture()
    peers=np.array([[0.,0.]])
    # 1.75 m center gap exceeds the 1 m hull gap but is inside the optional
    # tracking buffer; permit increasing separation, never approaching.
    assert teacher._peer_segment_safe(np.array([1.75,0.]),np.array([2.5,0.]),peers)
    assert not teacher._peer_segment_safe(np.array([1.75,0.]),np.array([1.7,0.]),peers)


def test_goal_search_recovers_from_a_peer_blocked_grid_cell_without_faking_map_free():
    mapper,teacher,states,active=fixture()
    states[:,0,:2]=torch.tensor([-.85,-2.]);states[:,1,:2]=torch.tensor([.85,-2.])
    before=mapper.state.clone()
    teacher.act(states,active,0)
    target=teacher.act(states,active,2)
    assert target['selected_goals']==4
    for world in range(2):
        for agent in range(2):
            goal=teacher.goals[world][agent]
            np.testing.assert_array_equal(goal.route_xy[0],states[world,agent,:2].numpy())
            peer=states[world,1-agent,:2].numpy()[None]
            assert teacher._peer_segment_safe(goal.route_xy[0],goal.route_xy[1],peer)
    assert torch.equal(before,mapper.state)
