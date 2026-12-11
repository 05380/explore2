"""Training-only geometry/state summaries; never modify observed map or Actor.

Reference free space is voxel-centre launch connectivity, not a guarantee of
body-sized traversability. Gaps use the existing conservative body envelope.
All features are pre-action quantities, with no future trajectory labels.
"""
import torch
import torch.nn.functional as F

from .isaac_single_env import quaternion_yaw_wxyz
from .learned_viewpoint import goal_features


@torch.no_grad()
def privileged_observation(backend, state, critic):
    if not backend.training_mode:
        raise RuntimeError('privileged critic observations are training-only')
    m, reference, goal = backend.mapper, backend.volume_reference, backend.viewpoint_reference
    if reference is None:
        raise ValueError('privileged critic requires physical volume reference')
    remaining = reference.mask & ~m.seen_free_voxels
    channels = torch.stack((reference.solid.float(),reference.mask.float(),remaining.float()),1)
    truth_map = F.adaptive_avg_pool3d(channels,critic['global_map'].shape[-3:])
    center = m.origin_xyz+m.size_xyz*.5
    position = ((state[...,:3]-center)/(m.size_xyz*.5)).clamp(-2,2)
    quat = state[...,3:7]
    quat = torch.where(quat[...,:1]<0,-quat,quat)
    physical = torch.cat((position,quat,state[...,7:10]/2.,state[...,10:13]/2.),-1)
    pose = torch.cat((state[...,:3],quaternion_yaw_wxyz(quat)[...,None]),-1)
    held_goal = goal_features(goal.positions,goal.yaws,pose,goal.settings['horizontal_range_m'])
    age = ((backend.episodes.steps[:,None]-goal.selected_steps)/goal.hz/5.).clamp(0,1)
    progress = (goal.accumulated_volume/10.).clamp(0,1)
    offsets = state.new_tensor([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    samples = state[...,:3].unsqueeze(-2)+offsets
    if backend.clearance.centers.shape[1]:
        gaps = backend.clearance.surface_gap(samples.flatten(1,2)).reshape(*state.shape[:2],7)
    else:
        gaps = state.new_full((*state.shape[:2],7),10.)
    remaining_fraction = remaining.sum((1,2,3))/reference.mask.sum((1,2,3)).clamp_min(1)
    agent = torch.cat((physical,held_goal,age[...,None],progress[...,None],goal.valid[...,None].float(),
        (gaps/10.).clamp(-1,1),remaining_fraction[:,None,None].expand(-1,m.agents,1)),-1)
    if agent.shape[-1] != 29:
        raise RuntimeError('privileged agent contract width mismatch')
    if backend.cfg['network'].get('critic_privileged_version') == 'geometry_pedestrians_v4':
        # Current closest pedestrian truth (not future path/turn direction).
        scene = backend.pedestrians
        positions, velocities = scene.state_at(backend._lidar_now_s[:, None])
        relative = positions[:, 0, None]-state[:, :, None, :3]
        relative_v = velocities[:, 0, None]-state[:, :, None, 7:10]
        index = relative.norm(dim=-1).argmin(-1)
        gather = index[..., None, None].expand(-1, -1, 1, 3)
        p = relative.gather(2, gather).squeeze(2)/40.
        v = relative_v.gather(2, gather).squeeze(2)/4.
        size = state.new_tensor([scene.cfg['radius_m']/2, scene.cfg['height_m']/3])
        closest = torch.cat((p, v, size.expand(*state.shape[:2], 2),
                             relative.norm(dim=-1).amin(-1, keepdim=True)/40.), -1)
        agent = torch.cat((agent, closest.clamp(-5, 5)), -1)
    return dict(critic, global_map=torch.cat((critic['global_map'],truth_map),1), privileged_agent=agent)
