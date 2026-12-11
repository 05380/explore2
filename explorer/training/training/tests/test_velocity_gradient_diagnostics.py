from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer,parameter_gradient_norm
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from test_velocity_volume95_fresh import CONFIG


def test_gradient_measurement_does_not_modify_gradients_and_handles_unused_parameters():
    a=torch.nn.Parameter(torch.zeros(2));b=torch.nn.Parameter(torch.zeros(1))
    a.grad=torch.tensor([3.,4.])
    assert parameter_gradient_norm([a,b])==5.
    torch.testing.assert_close(a.grad,torch.tensor([3.,4.]),rtol=0,atol=0)
    assert parameter_gradient_norm([b])==0.


@pytest.mark.parametrize('agents', [2, 3])
def test_real_ppo_update_logs_gradient_components_and_keeps_default_value_clip_equivalent(tmp_path, agents):
    cfg=deepcopy(load_velocity_exploration_config(CONFIG))
    cfg['training'].update(device='cpu',output_dir=str(tmp_path/'one'))
    cfg['ppo'].update(num_steps=2,recurrent_sequence_length=2,update_epochs=1,num_minibatches=1)
    first=VelocityMAPPOTrainer(cfg,SimpleNamespace(num_agents=agents))
    second_cfg=deepcopy(cfg);second_cfg['training']['output_dir']=str(tmp_path/'two')
    second_cfg['ppo']['value_clip_range']=.2
    second=VelocityMAPPOTrainer(second_cfg,SimpleNamespace(num_agents=agents))
    shape=(2,1,agents)
    observation=dict(depth=torch.ones(*shape,4,40,64),local_map=torch.zeros(*shape,5,8,32,32),
        ego=torch.zeros(*shape,15),task=torch.zeros(*shape,12),neighbors=torch.zeros(*shape,agents-1,11),
        neighbor_valid=torch.ones(*shape,agents-1,dtype=torch.bool))
    starts=torch.zeros(*shape,dtype=torch.bool);hidden=torch.zeros(*shape,256)
    actions=torch.zeros(*shape,4)
    with torch.no_grad():
        log,_=first.actor.evaluate_sequence(observation,hidden[0],actions,starts)
    batch=dict(observations=observation,hidden=hidden,actions=actions,episode_starts=starts,
        critic=dict(agent_state=torch.zeros(*shape,32),global_map=torch.zeros(2,1,4,8,16,16)),
        log_probs=log,advantages=torch.arange(2*agents,dtype=torch.float32).reshape(shape)-(2*agents-1)/2,
        values=torch.zeros(shape),returns=torch.full(shape,2.))
    torch.manual_seed(77);one=first.update(batch)
    torch.manual_seed(77);two=second.update(batch)
    for p,q in zip(first.parameters,second.parameters):torch.testing.assert_close(p,q,rtol=0,atol=0)
    assert one['optimization/return_mean']==2. and one['optimization/return_std']==0.
    assert one['optimization/raw_advantage_std']>0
    a=one['optimization/actor_gradient_norm'];c=one['optimization/critic_gradient_norm']
    assert a>0 and c>0
    assert one['policy/gradient_norm']==pytest.approx((a*a+c*c)**.5,rel=1e-5)
    assert one['optimization/global_gradient_clip_fraction'] in (0.,1.)
    assert one==two
