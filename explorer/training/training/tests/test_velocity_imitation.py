from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.velocity_imitation import imitation_coefficient, masked_imitation_loss
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from racer_rmappo.velocity_exploration_model import VelocityExplorationActor
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from test_velocity_exploration_v1 import THREE_AGENT_CONFIG, _observations


def test_invalid_translation_labels_do_not_push_policy_toward_hover():
    predicted=torch.tensor([[[.2,.1,.1,.2]]],requires_grad=True)
    labels=torch.tensor([[[float('nan'),float('nan'),float('nan'),.8]]])
    mask=torch.tensor([[[False,False,False,True]]])
    loss=masked_imitation_loss(predicted,labels,mask);loss.backward()
    assert loss.item()==pytest.approx(.36)
    assert predicted.grad[...,:3].abs().sum()==0
    assert predicted.grad[...,3]<0
    empty=masked_imitation_loss(predicted,labels,torch.zeros_like(mask))
    assert empty.item()==0


def test_imitation_schedule_is_relative_to_teacher_start_not_old_policy_age():
    settings=dict(enabled=True,imitation_initial_weight=.1,imitation_decay_transitions=1000000)
    assert imitation_coefficient(settings,1032192,1032192)==pytest.approx(.1)
    assert imitation_coefficient(settings,1532192,1032192)==pytest.approx(.05)
    assert imitation_coefficient(settings,2032192,1032192)==0
    assert imitation_coefficient({},0,0)==0


def test_requesting_means_preserves_policy_likelihood_and_recurrent_resets():
    actor=VelocityExplorationActor().eval()
    obs=_observations(worlds=1,agents=3)
    sequence={k:torch.stack([v,v,v]) for k,v in obs.items()}
    hidden=actor.initial_hidden(1,3,'cpu')
    actions=torch.zeros(3,1,3,4)
    starts=torch.zeros(3,1,3,dtype=torch.bool);starts[0]=True;starts[2]=True
    a=actor.evaluate_sequence(sequence,hidden,actions,starts)
    b=actor.evaluate_sequence(sequence,hidden,actions,starts,return_means=True)
    torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
    torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)
    torch.testing.assert_close(b[2][0],b[2][2],rtol=0,atol=0)
    assert b[2].shape==(3,1,3,4)


def test_auxiliary_loss_reaches_the_real_actor_and_survives_checkpoint_resume(tmp_path):
    cfg=deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['training'].update(device='cpu',output_dir=str(tmp_path))
    cfg['ppo'].update(num_steps=2,recurrent_sequence_length=2,num_minibatches=1,update_epochs=1)
    cfg['training_teacher']=dict(enabled=True,imitation_initial_weight=.5,imitation_decay_transitions=1000000)
    trainer=VelocityMAPPOTrainer(cfg,SimpleNamespace(num_agents=3))
    trainer.teacher_origin_agent_transitions=1032192
    trainer.agent_transitions=1032192
    obs=_observations(worlds=1,agents=3)
    sequence={k:torch.stack([v,v]) for k,v in obs.items()}
    hidden=trainer.actor.initial_hidden(1,3,'cpu')
    actions=torch.zeros(2,1,3,4)
    starts=torch.zeros(2,1,3,dtype=torch.bool)
    with torch.no_grad():
        logs,_=trainer.actor.evaluate_sequence(sequence,hidden,actions,starts)
    batch=dict(observations=sequence,actions=actions,episode_starts=starts,hidden=torch.stack([hidden,hidden]),
        critic={'agent_state':torch.zeros(2,1,3,32),'global_map':torch.zeros(2,1,4,8,16,16)},
        log_probs=logs,advantages=torch.zeros(2,1,3),values=torch.zeros(2,1,3),returns=torch.zeros(2,1,3),
        teacher_actions=torch.full((2,1,3,4),.6),teacher_mask=torch.ones(2,1,3,4,dtype=torch.bool))
    before=trainer.actor.action_mean.weight.detach().clone()
    metrics=trainer.update(batch)
    assert metrics['loss/imitation']>0 and metrics['imitation/weight']==.5
    assert not torch.equal(before,trainer.actor.action_mean.weight)
    path=trainer.save('guided.pt')
    target=VelocityMAPPOTrainer(cfg,SimpleNamespace(num_agents=3,training_teacher=object()))
    target.load(path)
    assert target.teacher_origin_agent_transitions==1032192


def test_guided_training_rejects_short_or_mismatched_teacher_validation(tmp_path):
    import hashlib,json
    from pathlib import Path
    from racer_rmappo.velocity_imitation import validate_teacher_receipt
    import racer_rmappo.observed_viewpoint_teacher as implementation
    source=Path(implementation.__file__)
    data=dict(schema='observed_viewpoint_teacher_probe_v1',passed=True,ready_for_imitation=True,
        source_unchanged=True,steps=600,worlds=2,metrics={'home_coverage':.1},teacher_settings={'height_m':1.5},
        source_manifest={'training/racer_rmappo/observed_viewpoint_teacher.py':hashlib.sha256(source.read_bytes()).hexdigest()},
        flight_model_contract={'unit_test_fixture':True})
    receipt=tmp_path/'unit_test_receipt.json';receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='full 8-world'):
        validate_teacher_receipt(receipt,{'enabled':True,'height_m':1.5})
    data.update(steps=2400,worlds=8);receipt.write_text(json.dumps(data))
    assert validate_teacher_receipt(receipt,{'enabled':True,'height_m':1.5})['path']==str(receipt)
    with pytest.raises(ValueError,match='setting differs'):
        validate_teacher_receipt(receipt,{'enabled':True,'height_m':2.})
    data['source_manifest']['training/racer_rmappo/observed_viewpoint_teacher.py']='old'
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='source differs'):
        validate_teacher_receipt(receipt,{'enabled':True,'height_m':1.5})


def test_online_teacher_statistics_cannot_replace_tensor_critic_values(tmp_path):
    import numpy as np
    cfg=deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['training'].update(device='cpu',output_dir=str(tmp_path))
    cfg['ppo'].update(num_steps=2,recurrent_sequence_length=2)
    cfg['training_teacher']=dict(enabled=True,reward_enabled=True)
    obs=_observations(worlds=1,agents=3)
    critic={'agent_state':torch.zeros(1,3,32),'global_map':torch.zeros(1,4,8,16,16)}

    class Expert:
        cfg={'reward_scale':.25}
        def act(self,*args,**kwargs):
            return dict(actions=torch.zeros(1,3,4),mask=torch.ones(1,3,4,dtype=torch.bool),selected_goals=3)
        def transition(self,info):
            return torch.full((1,3),.25),dict(arrivals=np.zeros((1,3)),
                teacher_potential=torch.ones(1,3),teacher_arrival=torch.zeros(1,3))

    class Backend:
        num_worlds=1;num_agents=3;control_steps=0
        training_teacher=Expert()
        probe=SimpleNamespace(state=lambda **kwargs:torch.zeros(1,3,13))
        scheduler=SimpleNamespace(active_region=torch.tensor([[0,1,2]]))
        history=SimpleNamespace(depth=torch.zeros(1,3,4,40,64))
        def step(self,action):
            self.control_steps+=1
            info=dict(reward_components={'step':torch.zeros(1,3)},collision=torch.zeros(1,3,dtype=torch.bool),
                home_coverage=torch.zeros(1,3),assigned_new_voxels=torch.zeros(1,3),team_unique_new_voxels=torch.zeros(1),
                position_local=torch.zeros(1,3,3),supporting=torch.zeros(1,3,dtype=torch.bool),
                velocity_local=torch.zeros(1,3,3),
                team_completed=torch.zeros(1,dtype=torch.bool),nearest_peer_center_distance_m=torch.full((1,3),3.),
                body_velocity_local_mps=torch.zeros(1,3,3),command_body_velocity_mps=torch.zeros(1,3,3),
                command_yaw_rate_rps=torch.zeros(1,3),measured_yaw_rate_rps=torch.zeros(1,3))
            return obs,critic,torch.zeros(1,3),torch.zeros(1,dtype=torch.bool),info

    backend=Backend();trainer=VelocityMAPPOTrainer(cfg,backend)
    hidden=trainer.actor.initial_hidden(1,3,'cpu')
    batch,*_,metrics=trainer.collect(obs,critic,hidden,torch.ones(1,3,dtype=torch.bool))
    assert batch['values'].shape==(2,1,3) and torch.isfinite(batch['values']).all()
    assert batch['teacher_mask'].shape==(2,1,3,4)
    torch.testing.assert_close(batch['rewards'],torch.full((2,1,3),.25))
    assert metrics['teacher/selected_goal_fraction']==1.
    assert metrics['agent/2/mean_body_vx_mps']==0.
    assert metrics['teacher/agent_2/translation_label_fraction']==1.
    assert metrics['teacher/agent_2/forward_label_fraction']==0.
    assert metrics['teacher/agent_2/translation_label_off_height_fraction']==1.
