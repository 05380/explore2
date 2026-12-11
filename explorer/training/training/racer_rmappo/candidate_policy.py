"""Versioned 64+2 observed-map policy. No scene truth or legacy velocity heads.

The first single-drone actor/critic share observed inputs. Candidate ordering is
not a semantic ID: attention has no slot positional embedding, and the action
always carries the frozen batch ID. Multi-drone clocks/communication are not
implemented here.
"""
from dataclasses import dataclass
from types import MappingProxyType
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .exploration_mapping import UNKNOWN, FREE, OCCUPIED

SCHEMA = 'exploration_candidate_ppo_v1'
CANDIDATE_DIM, EGO_DIM = 14, 18
MAP_SHAPE = (12, 12, 10)
TENSOR_KEYS = ('candidates', 'ego', 'map_patch', 'present', 'action_mask')


def body_vector(vector, yaw):
    x,y,z=vector;c,s=math.cos(yaw),math.sin(yaw)
    return np.array([c*x+s*y,-s*x+c*y,z])


@dataclass(frozen=True)
class CandidateObservation:
    batch: object
    time_s: float
    tensors: dict

    def resolve(self, action, batch_id):
        if batch_id!=self.batch.batch_id:
            raise ValueError('stale candidate observation')
        if not isinstance(action,(int,np.integer)) or not 0<=action<len(self.tensors['action_mask']):
            raise ValueError('invalid candidate action')
        if not self.tensors['action_mask'][action]:
            raise ValueError('masked candidate action')
        return self.batch.resolve(action,batch_id)


def encode_observation(snapshot,batch,state,*,now,limits,features,history=(),active=None,
                       remaining_trajectory_s=0.,goal_elapsed_s=0.,episode_remaining=1.,
                       last_measured_novelty=0,braking=False,allow_new_goal=True):
    if batch.episode_id!=snapshot.episode_id or batch.map_revision!=snapshot.revision:
        raise ValueError('candidate snapshot identity mismatch')
    if len(batch.slots) not in (32,64):raise ValueError('expected 32 or 64 pose slots')
    pos=np.asarray(state['position_m']);yaw=float(state['yaw_rad'])
    tokens=np.zeros((len(batch.slots),CANDIDATE_DIM),np.float32)
    present=np.array([p is not None for p in batch.slots],bool)
    for i,pose in enumerate(batch.slots):
        if pose is None:continue
        f=features.get(pose.candidate_id,{})
        previous=[h for h in history if math.dist(h['position_m'],pose.position_m)<.6 and
                  abs(math.atan2(math.sin(h['yaw_rad']-pose.yaw_rad),math.cos(h['yaw_rad']-pose.yaw_rad)))<.4]
        delta=pose.yaw_rad-yaw
        same=active is not None and math.dist(active.position_m,pose.position_m)<.1 and abs(math.atan2(math.sin(active.yaw_rad-pose.yaw_rad),math.cos(active.yaw_rad-pose.yaw_rad)))<.1
        age=min((now-max(h['time_s'] for h in previous))/60.,1.) if previous else 1.
        tokens[i]=[*body_vector(np.asarray(pose.position_m)-pos,yaw)/8.,math.sin(delta),math.cos(delta),
            pose.path_length_m/8.,f.get('estimated_unknown_hits',0)/64.,
            math.log1p(f.get('clearance_support_score',0))/4.,min(len(previous)/5.,1.),float(same),
            float(pose.source=='frontier_view'),float(pose.source=='clearance_view'),
            float(pose.source=='route_node'),age]
    target=np.zeros(3) if active is None else body_vector(np.array(active.position_m)-pos,yaw)/8.
    goal_yaw=0. if active is None else active.yaw_rad-yaw
    ego=np.array([*body_vector(state['linear_velocity_mps'],yaw)/limits.speed,
        math.sin(yaw),math.cos(yaw),state['up_z'],(pos[2]-snapshot.spec.origin[2])/(snapshot.spec.shape[2]*snapshot.spec.resolution),
        float(active is not None),*target,math.sin(goal_yaw),math.cos(goal_yaw),
        min(max(remaining_trajectory_s,0)/30.,1.),episode_remaining,last_measured_novelty/500.,
        float(braking),min(goal_elapsed_s/30.,1.)],np.float32)
    # World-axis local patch; yaw in ego ties this to body-relative candidates.
    center=np.array(snapshot.spec.index(pos));start=center-np.array(MAP_SHAPE)//2
    indices=np.indices(MAP_SHAPE).reshape(3,-1).T+start
    valid=np.all((indices>=0)&(indices<snapshot.spec.shape),axis=1)
    values=np.full(len(indices),UNKNOWN,np.int8);seen=np.zeros(len(indices),bool);prior=seen.copy()
    idx=tuple(indices[valid].T);values[valid]=snapshot.state[idx];seen[valid]=snapshot.sensor_seen[idx];prior[valid]=snapshot.trusted_launch[idx]
    patch=np.stack([values==UNKNOWN,values==FREE,values==OCCUPIED,seen,prior]).reshape(5,*MAP_SHAPE).astype(np.float32)
    mask=np.array(batch.action_mask,bool);mask[:-2]&=allow_new_goal and not braking
    # During a certified stop the actuator accepts WAIT, not a replacement goal.
    if braking:mask[-2]=False
    tensors=dict(candidates=tokens,ego=ego,map_patch=patch,present=present,action_mask=mask)
    for array in tensors.values():
        if not np.isfinite(array).all():raise ValueError('nonfinite policy observation')
        array.setflags(write=False)
    return CandidateObservation(batch,float(now),MappingProxyType(tensors))


def stack_observations(observations,device='cpu'):
    keys=tuple(observations[0].tensors)
    if any(set(o.tensors)!=set(keys) for o in observations):raise ValueError('mixed observation schemas')
    return {k:torch.as_tensor(np.stack([o.tensors[k] for o in observations]),device=device) for k in keys}


class CandidateActorCritic(nn.Module):
    def __init__(self,width=64,layers=2,*,candidate_dim=CANDIDATE_DIM,ego_dim=EGO_DIM,map_channels=5,task_channels=0):
        super().__init__()
        self.policy_schema=SCHEMA;self.model_config=dict(width=width,layers=layers)
        self.map_encoder=nn.Sequential(nn.Conv3d(map_channels,16,3,stride=2,padding=1),nn.ELU(),
            nn.Conv3d(16,16,3,stride=2,padding=1),nn.ELU(),nn.AdaptiveAvgPool3d((2,2,2)),nn.Flatten())
        self.task_encoder=(nn.Sequential(nn.Conv3d(task_channels,8,3,padding=1),nn.ELU(),
            nn.AdaptiveAvgPool3d((2,2,1)),nn.Flatten()) if task_channels else None)
        self.ego_encoder=nn.Sequential(nn.Linear(ego_dim+128+(32 if task_channels else 0),width),nn.LayerNorm(width),nn.ELU())
        self.candidate_encoder=nn.Sequential(nn.Linear(candidate_dim,width),nn.LayerNorm(width),nn.ELU())
        layer=nn.TransformerEncoderLayer(width,4,width*2,dropout=0.,activation='gelu',batch_first=True)
        self.attention=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.pose_logit=nn.Linear(width,1);self.special_logits=nn.Linear(width,2);self.value=nn.Linear(width,1)
        nn.init.orthogonal_(self.pose_logit.weight,.01);nn.init.zeros_(self.pose_logit.bias)
        nn.init.orthogonal_(self.special_logits.weight,.01)
        # Learnable initialization only: reduce accidental repeated WAIT/cancel
        # in the first rollout. Both actions remain policy choices.
        with torch.no_grad():self.special_logits.bias.copy_(torch.tensor([1.,-2.]))

    def forward(self,obs):
        context=[obs['ego'],self.map_encoder(obs['map_patch'])]
        if self.task_encoder is not None:context.append(self.task_encoder(obs['task_map']))
        ego=self.ego_encoder(torch.cat(context,-1))
        candidates=self.candidate_encoder(obs['candidates'])
        tokens=torch.cat([ego[:,None],candidates],dim=1)
        pad=torch.cat([torch.zeros((len(ego),1),dtype=torch.bool,device=ego.device),~obs['present']],dim=1)
        encoded=self.attention(tokens,src_key_padding_mask=pad)
        logits=torch.cat([self.pose_logit(encoded[:,1:]).squeeze(-1),self.special_logits(encoded[:,0])],dim=1)
        if not obs['action_mask'].any(-1).all():raise ValueError('no valid action')
        logits=logits.masked_fill(~obs['action_mask'],-torch.inf)
        return Categorical(logits=logits),self.value(encoded[:,0]).squeeze(-1)


def transition_reward(new_sensor_voxels,elapsed_s,path_m,*,switched=False,planner_failed=False,
                      safety_override=False,terminated=False,successful=False):
    if new_sensor_voxels<0 or elapsed_s<0 or path_m<0:raise ValueError('negative transition quantities')
    components=dict(measured_information=new_sensor_voxels/500.,time=-.02*elapsed_s,
        travel=-.02*path_m,target_switch=-.1*int(switched),planner_failure=-.2*int(planner_failed),
        safety_override=-.2*int(safety_override),terminal_failure=-10.*int(terminated and not successful))
    return sum(components.values()),components


def elapsed_gae(rewards,values,next_values,terminated,truncated,elapsed_s,gamma=.99,lam=.95):
    """Time limits bootstrap from final observation; never recurse across reset."""
    advantages=torch.zeros_like(rewards);tail=torch.zeros_like(rewards[-1])
    for i in reversed(range(len(rewards))):
        discount=gamma**elapsed_s[i]
        delta=rewards[i]+discount*(~terminated[i])*next_values[i]-values[i]
        tail=delta+discount*(lam**elapsed_s[i])*(~(terminated[i]|truncated[i]))*tail
        advantages[i]=tail
    return advantages,advantages+values
