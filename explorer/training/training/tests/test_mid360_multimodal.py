"""Causal history, goal commitment and training-only privilege integration."""
from copy import deepcopy
from types import SimpleNamespace
import math

import pytest
import torch

from test_mid360 import config, state, training_backend_fixture, sensor
from racer_rmappo.mid360_sensor import LidarSensorHistory
from racer_rmappo.multimodal_lidar import LidarFrameAttention
from racer_rmappo.velocity_exploration_model import make_velocity_actor, CentralizedTeamTransformerCritic
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from racer_rmappo.mid360_contract import require_sensor_compatibility, validate_mid360


def test_scan_metadata_tracks_pose_time_and_selective_reset():
    h=LidarSensorHistory(2,2,8,40,64,device='cpu')
    s=state(); image=torch.ones(2,2,40,64); valid=torch.ones_like(image,dtype=torch.bool)
    h.append_scan(image,valid,torch.tensor([True,False]),poses=s[...,:7],times=torch.tensor([.1,0.]))
    moved=s.clone();moved[0,:,0]+=1
    moved[0,:,3]=math.cos(math.pi/4);moved[0,:,6]=math.sin(math.pi/4)
    meta,available=h.relative_metadata(moved,torch.tensor([.3,0.]),distance_scale=40.)
    assert available[0,:,-1].all() and not available[0,:,:-1].any() and not available[1].any()
    torch.testing.assert_close(meta[0,:,-1,0],torch.full((2,),.2))
    # Past origin is behind world X, which is current body +Y after a 90-degree yaw.
    torch.testing.assert_close(meta[0,:,-1,1:4],torch.tensor([0.,.025,0.]).expand(2,3),atol=1e-7,rtol=1e-5)
    torch.testing.assert_close(meta[0,:,-1,4:],torch.tensor([2**-.5,0.,0.,-2**-.5]).expand(2,4))
    before=h.scan_poses.clone()
    h.append_scan(image,valid,torch.tensor([False,False]),poses=moved[...,:7],times=torch.tensor([.3,0.]))
    torch.testing.assert_close(h.scan_poses,before)
    h.reset_indices([1]);assert h.scan_available[0,-1]
    h.reset_indices([0]);assert not h.scan_available.any() and not h.scan_poses.any()
    assert available[0,:,-1].all()  # Previously returned rollout snapshot is immutable.


def test_sensor_retains_frame_end_pose_when_vehicle_moves_before_capture():
    lidar=sensor(worlds=1);s=state(1)
    for _ in range(15):lidar.advance(s,s)
    moved=s.clone();moved[...,0]+=1
    lidar.advance(s,moved)
    result=lidar.capture()
    torch.testing.assert_close(result['frame_pose_local'],s[...,:7])
    assert result['frame_age_s'].item()==pytest.approx(1/150)
    assert result['sensor_time_s'].item()==pytest.approx(16/150)
    lidar.reset_indices([0]);assert not lidar.frame_poses.any()
    lidar.close()


def test_frame_attention_masks_missing_history_and_uses_age_and_motion():
    torch.manual_seed(9)
    net=LidarFrameAttention().eval()
    frames=torch.randn(2,8,128);meta=torch.zeros(2,8,8)
    valid=torch.zeros(2,8,dtype=torch.bool);valid[0,-1]=True
    before=net(frames,meta,valid)
    changed=frames.clone();changed[~valid]=100.
    metadata=meta.clone();metadata[~valid]=100.
    torch.testing.assert_close(before,net(changed,metadata,valid))
    assert torch.isfinite(before).all()  # Includes fully empty startup row.
    meta[0,-1,0]=.5;meta[0,-1,1]=.2
    assert not torch.allclose(before[0],net(frames,meta,valid)[0])


def test_goal_commitment_arrival_expiry_and_observed_obstacle():
    b,lidar,s=training_backend_fixture();r=b.viewpoint_reference
    r.update(s,b.scheduler.active_region,b.episodes.steps)
    assert r.due(torch.tensor([0]),s).all()
    r.accept(torch.zeros(1,2,4),s,b.episodes.steps,mask=torch.ones(1,2,dtype=torch.bool))
    # Decoded z=2.5 and zero xy/yaw means already at goal; hold at least .5 s.
    assert not r.due(torch.tensor([20]),s).any()
    assert r.due(torch.tensor([25]),s).all()
    r.positions[...,0]+=3
    assert not r.due(torch.tensor([25]),s).any()
    assert r.due(torch.tensor([50]),s).all()
    assert not r.due(torch.tensor([51]),s).any()  # Check at 10 Hz only.
    # Newly observed occupied goal bypasses minimum hold, unknown does not.
    cell,_=b.mapper._linear_cells(r.positions)
    b.mapper.state.flatten(1)[0,cell[0,0]]=1
    assert r.due(torch.tensor([5]),s).tolist()==[[True,False]]
    r.reset_indices([0]);assert r.due(torch.tensor([0]),s).all()
    lidar.close()


def test_privilege_changes_critic_input_without_changing_actor_observation():
    b,lidar,s=training_backend_fixture();b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    observation,critic,*_=b._build(s)
    before=b.mapper.state.clone()
    assert critic['global_map'].shape[1]==7 and critic['privileged_agent'].shape[-1]==29
    b.volume_reference.mask[:,:,:,:20]=False
    b.volume_reference.solid[:,:,:,:20]=True
    changed,privileged,*_=b._build(s)
    for key in observation:torch.testing.assert_close(observation[key],changed[key])
    assert not torch.equal(critic['global_map'],privileged['global_map'])
    torch.testing.assert_close(b.mapper.state,before)
    b.training_mode=False
    deployed,ordinary,*_=b._build(s)
    assert ordinary['global_map'].shape[1]==4 and 'privileged_agent' not in ordinary
    for key in observation:torch.testing.assert_close(observation[key],deployed[key])
    lidar.close()


def test_remaining_truth_masks_exclude_solid_and_already_seen_free():
    b,lidar,s=training_backend_fixture()
    b.mapper.seen_free_voxels[:,:,:,20:]=True
    b.volume_reference.mask[:,:,:,:20]=False
    b.volume_reference.solid[:,:,:,:20]=True
    _,critic,*_=b._build(s)
    assert not critic['global_map'][:,6].any()  # Everything connected is already seen.
    assert not critic['privileged_agent'][...,-1].any()
    lidar.close()


def test_critic_uses_privilege_and_memory_without_backpropagating_to_actor():
    torch.manual_seed(5)
    critic=CentralizedTeamTransformerCritic(40,7,privileged_agent_dim=29,policy_memory_dim=256)
    state_features=torch.randn(1,2,40);maps=torch.rand(1,7,4,8,8)
    hidden=torch.randn(1,2,256,requires_grad=True);privileged=torch.randn(1,2,29,requires_grad=True)
    value=critic(state_features,maps,privileged_agent=privileged,policy_memory=hidden)
    other=critic(state_features,maps,privileged_agent=privileged+1,policy_memory=hidden+1)
    assert not torch.allclose(value,other)
    value.square().mean().backward()
    assert hidden.grad is None and privileged.grad is None
    assert critic.memory_encoder[0].weight.grad.abs().sum()>0
    assert critic.privileged_encoder[0].weight.grad.abs().sum()>0


def test_v3_recurrent_replay_matches_steps_and_resets_memory():
    b,lidar,s=training_backend_fixture();obs=b._build(s)[0]
    actor=make_velocity_actor(b.cfg)
    # Empty sensor startup must produce finite actions and exact replay.
    hidden=actor.initial_hidden(1,2,'cpu')
    observations=[];actions=[];logs=[];starts=[]
    for tick in range(3):
        start=torch.full((1,2),tick==2,dtype=torch.bool)
        hidden=hidden*(~start)[...,None]
        current={k:v.clone() for k,v in obs.items()}
        current['goal_due'].fill_(tick!=1)
        with torch.no_grad():action,log,_,hidden=actor.step(current,hidden)
        observations.append(current);actions.append(action);logs.append(log);starts.append(start)
    stacked={k:torch.stack([o[k] for o in observations]) for k in obs}
    replay,_=actor.evaluate_sequence(stacked,actor.initial_hidden(1,2,'cpu'),torch.stack(actions),torch.stack(starts))
    torch.testing.assert_close(replay,torch.stack(logs),atol=1e-4,rtol=1e-4)
    (-replay.mean()).backward()
    assert actor.fusion.modality.grad.abs().sum()>0
    assert actor.goal_mean.weight.grad.abs().sum()>0 and actor.action_mean.weight.grad.abs().sum()>0
    lidar.close()


@pytest.mark.parametrize('dynamic', [False, True])
def test_v3_v4_collect_update_and_checkpoint_roundtrip(tmp_path,monkeypatch,dynamic):
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    if dynamic:
        from test_pedestrians import dynamic_backend
        b,lidar,s=dynamic_backend()
    else:
        b,lidar,s=training_backend_fixture()
    b.pose_teacher=None
    b.cfg['training'].update(device='cpu',output_dir=str(tmp_path))
    b.cfg['student_viewpoint']['teacher']['enabled']=False
    b.cfg['ppo'].update(num_steps=4,recurrent_sequence_length=2,num_minibatches=2,update_epochs=1)
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    for _ in range(15):lidar.advance(s,s)
    b._capture_lidar(None)
    b.mapper.state.fill_(0)
    def physics(self,velocity):
        self.control_steps+=1;self.episodes.steps+=1
        done=torch.tensor([self.control_steps==2])
        if done.any():
            self.episodes.steps.zero_();self.viewpoint_reference.reset_indices([0]);self.history.reset_indices([0])
            if getattr(self, 'dynamic_perception', None) is not None:
                self.dynamic_perception.reset_indices([0])
        obs,critic,*_=self._build(s)
        zeros=torch.zeros(1,2);z3=torch.zeros(1,2,3)
        info=dict(reward_components={'step':zeros},collision=zeros.bool(),home_coverage=zeros,
            assigned_new_voxels=zeros,team_unique_new_voxels=torch.zeros(1),position_local=s[...,:3],
            supporting=zeros.bool(),velocity_local=z3,team_completed=torch.zeros(1,dtype=torch.bool),
            nearest_peer_center_distance_m=zeros+3,body_velocity_local_mps=z3,
            command_body_velocity_mps=z3,command_yaw_rate_rps=zeros,measured_yaw_rate_rps=zeros)
        return obs,critic,torch.tensor([[.1,-.1]]),done,info
    monkeypatch.setattr(VelocityExplorationIsaacBackend,'step',physics)
    trainer=VelocityMAPPOTrainer(b.cfg,b)
    obs,critic,*_=b._build(s);hidden=trainer.actor.initial_hidden(1,2,'cpu')
    batch,*_=trainer.collect(obs,critic,hidden,torch.ones(1,2,dtype=torch.bool))
    torch.testing.assert_close(batch['critic']['policy_memory'].float(),batch['hidden'],atol=.001,rtol=.001)
    assert not batch['hidden'][2].any() and batch['hidden'][1].abs().sum()>0
    assert 'privileged_agent' not in batch['observations']
    if dynamic:
        assert batch['observations']['dynamic_obstacles'].shape[-1] == 14
        assert batch['critic']['privileged_agent'].shape[-1] == 38
    before=trainer.actor.goal_mean.weight.detach().clone()
    metrics=trainer.update(batch)
    assert math.isfinite(metrics['loss/total']) and not torch.equal(before,trainer.actor.goal_mean.weight)
    path=trainer.save('policy.pt')
    fresh=VelocityMAPPOTrainer(b.cfg,b);fresh.load(path)
    for a,c in zip(trainer.actor.parameters(),fresh.actor.parameters()):torch.testing.assert_close(a,c)
    for a,c in zip(trainer.critic.parameters(),fresh.critic.parameters()):torch.testing.assert_close(a,c)
    lidar.close()


@pytest.mark.parametrize('mutation',['history','memory','geometry','width'])
def test_v3_rejects_incomplete_feature_contracts(mutation):
    c=config()
    if mutation=='history':c['observation'].pop('scan_history_version')
    elif mutation=='memory':c['network']['critic_policy_memory_dim']=0
    elif mutation=='geometry':c['network']['critic_global_map_channels']=4
    else:c['network']['attention_width']=64
    with pytest.raises(ValueError):validate_mid360(c)


def test_v2_baseline_remains_loadable_but_cannot_resume_as_v3():
    from test_mid360 import ROOT
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    old=load_velocity_exploration_config(ROOT/'configs/exploration_student_mid360_sixteen_agent_50hz_v2_baseline.yaml')
    actor=make_velocity_actor(old)
    assert not actor.multimodal and actor.depth_encoder.network[0].in_channels==9
    with pytest.raises(ValueError):require_sensor_compatibility(old,config())
