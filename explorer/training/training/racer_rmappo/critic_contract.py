"""Versioned critic inputs. Actor/deployment contracts are independent."""
from __future__ import annotations

import copy
import torch
from .policy_contract import NAVIGATION, checkpoint_policy, policy_version

LEGACY_CRITIC = 'legacy_v1'
POSE_CRITIC = 'pose_v2'
BASE_FIELDS = ('position_x', 'position_y', 'position_z', 'velocity_x', 'velocity_y', 'velocity_z',
               'target_relative_x', 'target_relative_y', 'target_relative_z', 'target_distance',
               'clearance', 'coverage', 'episode_progress')
POSE_FIELDS = ('roll_rad', 'pitch_rad', 'sin_yaw', 'cos_yaw', 'sin_goal_yaw_error', 'cos_goal_yaw_error',
               'previous_forward_action', 'previous_left_action', 'previous_up_action', 'previous_yaw_action')

def critic_spec(version):
    if version not in (LEGACY_CRITIC, POSE_CRITIC):
        raise ValueError(f'unknown critic version: {version}')
    fields = BASE_FIELDS + (POSE_FIELDS if version == POSE_CRITIC else ())
    return {'version':version, 'state_dim':len(fields), 'fields':list(fields)}

def critic_version(cfg):
    version = cfg.get('critic', {}).get('version', LEGACY_CRITIC)
    critic_spec(version)
    if version == POSE_CRITIC and policy_version(cfg) != NAVIGATION:
        raise ValueError('pose_v2 critic requires navigation_v2 actor')
    return version

def checkpoint_critic(checkpoint):
    spec = checkpoint.get('critic_spec')
    cfg_version = critic_version(checkpoint.get('config', {}))
    if spec is None:
        # Only the known historical 13-field layout is inferred.
        version = LEGACY_CRITIC
    else:
        version = spec.get('version')
        if spec != critic_spec(version):
            raise ValueError('checkpoint critic contract is inconsistent')
    width = checkpoint['critic']['agent_encoder.0.weight'].shape[-1]
    if cfg_version != version or width != critic_spec(version)['state_dim']:
        raise ValueError('checkpoint critic config/weight/spec mismatch')
    return version

def append_pose_state(base, roll, pitch, yaw, yaw_error, previous_action):
    if base.shape[-1] != 13 or previous_action.shape != (*base.shape[:-1], 4):
        raise ValueError('pose critic requires 13 base fields and four previous actions')
    angles = torch.stack((roll, pitch, torch.sin(yaw), torch.cos(yaw),
                          torch.sin(yaw_error), torch.cos(yaw_error)), dim=-1)
    return torch.cat((base, angles, previous_action), dim=-1)

def migrate_pose_critic(checkpoint):
    """Explicit 13->23 extension, preserving old weights and Adam moments.

    New columns are zero, so the extra features initially have no effect on
    values. Old checkpoints use the verified actor-then-critic parameter order
    from RMAPPOTrainer; new checkpoints also record that order explicitly.
    """
    if checkpoint_policy(checkpoint) != NAVIGATION or checkpoint_critic(checkpoint) != LEGACY_CRITIC:
        raise ValueError('migration requires a navigation_v2 / legacy_v1 checkpoint')
    from .model import NavigationRecurrentActor, CentralizedCritic
    cfg = checkpoint['config']
    with torch.random.fork_rng(devices=[]):
        actor = NavigationRecurrentActor(frame_stack=cfg['actor_observation']['depth']['frame_stack'],
                                        hidden_size=cfg['ppo']['recurrent_hidden_size'])
        critic = CentralizedCritic(state_dim=13, hidden_size=cfg['ppo']['recurrent_hidden_size'])
    actor.load_state_dict(checkpoint['actor'])
    critic.load_state_dict(checkpoint['critic'])
    named = [('actor.'+n,p) for n,p in actor.named_parameters()] + [('critic.'+n,p) for n,p in critic.named_parameters()]
    names = [n for n,_ in named]
    if checkpoint.get('optimizer_parameter_names', names) != names:
        raise ValueError('optimizer parameter names/order mismatch')
    result = copy.deepcopy(checkpoint)
    weight_name = 'agent_encoder.0.weight'
    def pad(value):
        return torch.cat((value, value.new_zeros(value.shape[0], 10)), dim=-1)
    result['critic'][weight_name] = pad(result['critic'][weight_name])
    optimizer = result.get('optimizer')
    if optimizer is not None:
        groups = optimizer['param_groups']
        if len(groups) != 1 or len(groups[0]['params']) != len(named):
            raise ValueError('unsupported optimizer parameter grouping for migration')
        for pid,(name,param) in zip(groups[0]['params'], named):
            state = optimizer['state'].get(pid, {})
            for key,value in list(state.items()):
                if key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    if tuple(value.shape) != tuple(param.shape):
                        raise ValueError(f'optimizer moment shape mismatch for {name}')
                    if name == 'critic.'+weight_name:
                        state[key] = pad(value)
                elif key != 'step':
                    raise ValueError(f'unsupported optimizer state {key}')
    result['config']['critic'] = {'version':POSE_CRITIC}
    result['critic_spec'] = critic_spec(POSE_CRITIC)
    result['optimizer_parameter_names'] = names
    result['critic_migration'] = {'from':LEGACY_CRITIC,'to':POSE_CRITIC,
                                'new_columns':10,'initialization':'zero weights and Adam moments'}
    return result
