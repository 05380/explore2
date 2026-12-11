from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from racer_rmappo.explorable_volume import (
    ExplorableVolumeReference, launch_connected_free, solid_voxels, volume_feature_transfer,
)
from racer_rmappo.gpu_exploration_map import ResponsibilityScheduler
from racer_rmappo.velocity_coverage_diagnostics import VelocityCoverageDiagnostics
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from racer_rmappo.velocity_exploration_reward import ExplorationPotentialState, VelocityExplorationReward
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from test_velocity_coverage_diagnostics import make_mapper
from test_velocity_exploration_v1 import THREE_AGENT_CONFIG
from test_velocity_training_diagnostics import info


def volume_config():
    cfg = deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['mapping'].update(evaluation_coverage_metric='explorable_free_volume_v1',
                          responsibility_coverage_mode='voxel_volume', team_completion_coverage=.9,
                          reference_mode='frontier_centroid_xyz_v1')
    cfg['observation']['coverage_feature_version'] = 'observed_voxel_volume_v1'
    cfg['reward'].update(assigned_new_voxel=0., team_unique_new_voxel=0.,
                         assigned_new_area_m2=0., team_unique_new_area_m2=0.,
                         assigned_new_free_volume_m3=.12, team_unique_new_free_volume_m3=.0048)
    return cfg


def test_connected_volume_removes_only_sealed_air_not_all_difficult_unknown_space():
    free = np.ones((3, 5, 7), dtype=bool)
    free[:, :, 3] = False
    left = launch_connected_free(free, (1,2,1))
    assert left.sum() == 3*5*3
    assert not left[:,:,4:].any()
    free[1,2,3] = True
    assert np.array_equal(launch_connected_free(free, (1,2,1)), free)
    with pytest.raises(ValueError, match='launch seed'):
        launch_connected_free(~free, (1,2,1))


def test_run_connectivity_matches_independent_voxel_breadth_first_search():
    from collections import deque
    rng=np.random.default_rng(37)
    for _ in range(12):
        free=rng.random((4,5,6))>.35;free[1,2,3]=True
        expected=np.zeros_like(free);expected[1,2,3]=True
        queue=deque([(1,2,3)])
        while queue:
            point=queue.popleft()
            for axis in range(3):
                for direction in (-1,1):
                    other=list(point);other[axis]+=direction;other=tuple(other)
                    if (all(0<=other[i]<free.shape[i] for i in range(3)) and free[other] and not expected[other]):
                        expected[other]=True;queue.append(other)
        assert np.array_equal(launch_connected_free(free,(1,2,3)),expected)


def test_box_rotation_and_cylinder_reference_are_physical_solids_without_safety_inflation():
    shape, origin = (4,8,8), (-2.,-2.,0.)
    box = dict(shape='box', position_m=[0.,0.,1.],size_m=[2.,1.,2.],yaw_rad=0.)
    a = solid_voxels([box], shape, origin, .5)
    box['yaw_rad'] = np.pi/2
    b = solid_voxels([box], shape, origin, .5)
    assert a.sum() == b.sum() == 32
    assert not np.array_equal(a,b)
    tree = dict(shape='cylinder',position_m=[0.,0.,1.],size_m=[2.,2.,2.])
    solid = solid_voxels([tree],shape,origin,.5)
    assert solid[:,3:5,3:5].all()
    assert not solid[:,0,0].any()


def test_one_observed_height_is_one_quarter_volume_even_when_horizontal_coverage_is_full():
    mapper = make_mapper()
    reference = ExplorableVolumeReference(mapper, [[],[]])
    mapper.state[:,0] = 0
    measured = reference.measure(mapper.state)
    assert torch.allclose(measured['coverage'], torch.full((2,),.25))
    assert (mapper.state != -1).any(1).all()
    assert measured['observed_free_volume_m3'].tolist() == [8.,8.]
    mapper.state[:,1:] = 1  # falsely calling free space occupied must not complete volume
    assert measured['coverage'].tolist() == reference.measure(mapper.state)['coverage'].tolist()
    mapper.state.fill_(0)
    assert reference.measure(mapper.state)['coverage'].tolist() == [1.,1.]


def test_unknown_space_remains_in_fixed_denominator_and_false_free_solids_do_not_count():
    mapper = make_mapper()
    box = dict(shape='box',position_m=[-1.25,-1.25,.75],size_m=[.5,.5,.5])
    reference = ExplorableVolumeReference(mapper, [[box],[]])
    before = reference.total.clone()
    mapper.state.fill_(0)
    measure = reference.measure(mapper.state)
    assert measure['coverage'].tolist() == [1.,1.]
    assert measure['false_free_fraction'][0] > 0
    assert reference.counts[0]['solid_voxels'] == 1
    mapper.state[:,1:] = -1
    assert torch.equal(reference.total, before)
    assert (reference.measure(mapper.state)['coverage'] < .3).all()


def test_new_free_volume_is_deduplicated_across_height_reclassification_and_independent_reset():
    mapper = make_mapper()
    positions = torch.zeros(2,2,3); positions[...,2] = .5
    q = torch.zeros(2,2,4);q[...,0]=1
    depth = torch.full((2,2,1,1),float('inf'))
    first = mapper.fuse(depth,positions,q)
    assert (first['team_unique_new_free_voxels'] > 0).all()
    positions[...,2] = 1.5
    higher = mapper.fuse(depth,positions,q)
    assert (higher['team_unique_new_free_voxels'] > 0).all()
    assert not higher['team_unique_new_columns'].any()
    mapper.state.fill_(-1); mapper.score.zero_()
    again = mapper.fuse(depth,positions,q)
    assert not again['team_unique_new_free_voxels'].any()
    saved = mapper.seen_free_voxels[1].clone()
    mapper.reset_indices([0])
    assert torch.equal(mapper.seen_free_voxels[1],saved)
    assert not mapper.seen_free_voxels[0].any()


def test_actor_features_depend_on_observed_map_not_privileged_reference_geometry():
    mapper = make_mapper();mapper.responsibility_coverage_mode='voxel_volume'
    mapper.state[:,1:3] = 0
    scheduler = ResponsibilityScheduler(2,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    builder = VelocityObservationBuilder(mapper,scheduler,reference_mode='frontier_centroid_xyz_v1',
                                         local_shape_zyx=(4,6,6))
    state=torch.zeros(2,2,13);state[...,3]=1;state[...,2]=1.5
    inputs=(state,torch.ones(2,2,4,4,4),torch.zeros(2,2,4),torch.zeros(2,dtype=torch.long))
    before=builder.build(*inputs)[0]
    reference=ExplorableVolumeReference(mapper,[[],[]])
    reference.mask.zero_()  # oracle changes cannot alter actor tensors
    after=builder.build(*inputs)[0]
    assert all(torch.equal(before[k],after[k]) for k in before)
    assert before['task'].shape == (2,2,12)


def test_volume_feature_transfer_requires_explicit_flag_and_retains_adam(tmp_path):
    old=deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    old['training'].update(device='cpu',output_dir=str(tmp_path/'old'))
    trainer=VelocityMAPPOTrainer(old,SimpleNamespace())
    trainer.actor.action_mean.bias.sum().backward();trainer.optimizer.step()
    trainer.update_index,trainer.agent_transitions=474,17473536
    path=trainer.save('legacy.pt')
    new=volume_config();new['training'].update(device='cpu',output_dir=str(tmp_path/'new'))
    resumed=VelocityMAPPOTrainer(new,SimpleNamespace())
    with pytest.raises(ValueError,match='allow-volume-transfer'):
        resumed.load(path)
    resumed.load(path,allow_volume_transfer=True)
    assert resumed.update_index == 474 and resumed.agent_transitions == 17473536
    torch.testing.assert_close(trainer.optimizer.state[trainer.actor.action_mean.bias]['exp_avg'],
                                resumed.optimizer.state[resumed.actor.action_mean.bias]['exp_avg'],rtol=0,atol=0)
    changed=deepcopy(new);changed['observation']['ego_dim']+=1
    with pytest.raises(ValueError):
        volume_feature_transfer(old,changed,allow_transfer=True)


def test_volume_diagnostics_save_true_3d_and_auxiliary_horizontal_coverage_before_reset(tmp_path):
    mapper=make_mapper();mapper.state[:,0]=0
    reference=ExplorableVolumeReference(mapper,[[],[]])
    measurement=info();measurement['volume_metrics']=reference.measure(mapper.state)
    measurement['home_coverage']=measurement['volume_metrics']['region_coverage']
    tracker=VelocityCoverageDiagnostics(2,2,10,snapshot_steps=[1],volume_reference=reference)
    tracker(mapper,measurement)
    mapper.reset_indices([1])
    report=tracker.report(tmp_path/'maps.npz')
    final=report['final_measurement']
    assert final['whole_map_coverage']==[.25,.25]
    assert final['horizontal_whole_map_coverage']==[1.,1.]
    assert report['episode_ends'][0]['final_whole_map_coverage']==.25
    arrays=np.load(tmp_path/'maps.npz')
    assert arrays['step000001_world001_mapped_free_3d'].shape==(4,8,8)


def test_volume_reward_rewards_additional_free_height_but_does_not_pay_for_xy_columns():
    cfg=volume_config()
    reward=VelocityExplorationReward(cfg['reward'],.99)
    z=torch.zeros(1,3);p=ExplorationPotentialState(z,z,z,z)
    args=dict(assigned_new_voxels=z+100,team_unique_new_voxels=z+100,
              assigned_new_area_m2=z+100,team_unique_new_area_m2=z+100,
              obstacle_clearance_m=z+10,nearest_peer_center_distance_m=z+10,
              action=torch.zeros(1,3,4),previous_action=torch.zeros(1,3,4),potential_before=p,potential_after=p,
              elapsed_seconds=.1,collision=z.bool(),out_of_bounds=z.bool(),terminated=z.bool(),
              team_unique_new_free_volume_m3=z,assigned_new_free_volume_m3=z+.125)
    _,parts=reward.transition(**args)
    assert parts['information_gain'].mean()==pytest.approx(.015)
    args['assigned_new_free_volume_m3']=z
    _,parts=reward.transition(**args)
    assert parts['information_gain'].sum()==0
