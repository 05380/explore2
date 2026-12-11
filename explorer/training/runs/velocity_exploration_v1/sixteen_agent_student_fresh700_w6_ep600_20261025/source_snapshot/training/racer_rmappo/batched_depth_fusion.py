"""Torch/CUDA depth projection and exact voxel-ray masks for vector worlds.

The returned masks intentionally stop at the observed-map boundary.  Map
identity, watermarks, log odds and hysteresis remain owned by
``ObservedVoxelMap`` so reset and evidence provenance do not move into an
opaque device-side state machine.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from .depth_returns import ISAAC_RTX


def _rotation_wxyz(quaternions):
    q=torch.as_tensor(quaternions,dtype=torch.float64)
    if q.ndim!=2 or q.shape[1]!=4 or not torch.isfinite(q).all():
        raise ValueError('expected finite [world,4] wxyz quaternions')
    norm=torch.linalg.vector_norm(q,dim=1)
    if torch.any(torch.abs(norm-1)>1e-3):raise ValueError('expected unit wxyz quaternions')
    q=q/norm[:,None];w,x,y,z=q.unbind(1)
    return torch.stack((
        1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=1).reshape(-1,3,3)


def project_depth_rays_batched(depths,positions,quaternions,camera,kind,stride,device=None):
    """Project all valid HIT/MISS pixels and retain their world indices."""
    if kind not in ('distance_to_image_plane','distance_to_camera'):
        raise ValueError('unknown metric depth convention')
    if type(stride) is not int or stride<1:raise ValueError('positive integer stride required')
    depth=torch.as_tensor(depths,dtype=torch.float64,device=device)
    if depth.ndim!=3 or tuple(depth.shape[1:])!=(int(camera['height']),int(camera['width'])):
        raise ValueError('depth dimensions do not match calibration')
    worlds=depth.shape[0]
    position=torch.as_tensor(positions,dtype=torch.float64,device=depth.device)
    if position.shape!=(worlds,3) or not torch.isfinite(position).all():
        raise ValueError('invalid body positions')
    rotations=_rotation_wxyz(quaternions).to(depth.device)
    if len(rotations)!=worlds:raise ValueError('pose batch mismatch')
    fx,fy,cx,cy=(float(camera[k]) for k in ('fx','fy','cx','cy'))
    near,far=float(camera['min_depth_m']),float(camera['max_depth_m'])
    if not np.isfinite([fx,fy,cx,cy,near,far]).all() or min(fx,fy,near)<=0 or far<=near:
        raise ValueError('invalid calibration/range')
    forward=torch.as_tensor(camera['forward_axis_body'],dtype=torch.float64,device=depth.device)
    up=torch.as_tensor(camera['up_axis_body'],dtype=torch.float64,device=depth.device)
    mount=torch.as_tensor(camera['mount_position_body_m'],dtype=torch.float64,device=depth.device)
    if any(v.shape!=(3,) for v in (forward,up,mount)) or not all(torch.isfinite(v).all() for v in (forward,up,mount)):
        raise ValueError('invalid camera extrinsics')
    forward=forward/torch.linalg.vector_norm(forward);up=up/torch.linalg.vector_norm(up)
    if abs(float(torch.dot(forward,up)))>1e-5:raise ValueError('camera axes must be orthogonal')
    right=torch.linalg.cross(forward,up)
    d=depth[:,::stride,::stride]
    rows=torch.arange(0,depth.shape[1],stride,dtype=torch.float64,device=depth.device)
    cols=torch.arange(0,depth.shape[2],stride,dtype=torch.float64,device=depth.device)
    v,u=torch.meshgrid(rows,cols,indexing='ij')
    u=u.expand(worlds,-1,-1).reshape(-1);v=v.expand(worlds,-1,-1).reshape(-1)
    d=d.reshape(-1);world_ids=torch.arange(worlds,device=depth.device).repeat_interleave(u.numel()//worlds)
    finite=torch.isfinite(d)
    hit=finite&(d>=near)&(d<=far)
    miss=torch.zeros_like(hit)
    if camera.get('depth_return_contract','finite_hits_only_v1')==ISAAC_RTX:
        miss=torch.isposinf(d)|(finite&(d>far))
    elif camera.get('depth_return_contract','finite_hits_only_v1')!='finite_hits_only_v1':
        raise ValueError('unsupported depth return contract')
    valid=hit|miss
    d=torch.where(hit,d,torch.full_like(d,far))[valid]
    hit=hit[valid];u=u[valid];v=v[valid];world_ids=world_ids[valid]
    rays=(forward[None,:]+((u-cx)/fx)[:,None]*right[None,:]-
          ((v-cy)/fy)[:,None]*up[None,:])
    if kind=='distance_to_camera':rays=rays/torch.linalg.vector_norm(rays,dim=1,keepdim=True)
    rotations=rotations[world_ids]
    world_rays=torch.bmm(rotations,rays[:,:,None]).squeeze(2)
    camera_positions=position[world_ids]+torch.matmul(rotations,mount)
    return (camera_positions+near*world_rays,camera_positions+d[:,None]*world_rays,
            hit,world_ids)


def ray_cells_mask_batched(spec,starts,ends,world_ids,worlds,device=None):
    """Union ray masks with the same clipping/DDA rules as the NumPy version."""
    starts=torch.as_tensor(starts,dtype=torch.float64,device=device)
    ends=torch.as_tensor(ends,dtype=torch.float64,device=starts.device)
    world_ids=torch.as_tensor(world_ids,dtype=torch.long,device=starts.device)
    if (starts.ndim!=2 or starts.shape[1:]!=(3,) or starts.shape!=ends.shape or
            world_ids.shape!=(len(starts),) or not torch.isfinite(starts).all() or
            not torch.isfinite(ends).all() or torch.any((world_ids<0)|(world_ids>=worlds))):
        raise ValueError('invalid batched ray endpoints/world ids')
    shape=tuple(int(n) for n in spec.shape);volume=int(np.prod(shape))
    visited=torch.zeros(worlds*volume,dtype=torch.bool,device=starts.device)
    if not len(starts):return visited.reshape(worlds,*shape)
    lower=torch.as_tensor(spec.origin,dtype=torch.float64,device=starts.device)
    upper=lower+torch.as_tensor(shape,dtype=torch.float64,device=starts.device)*spec.resolution
    delta=ends-starts;enter=torch.zeros(len(starts),dtype=torch.float64,device=starts.device)
    leave=torch.ones_like(enter);valid=torch.ones(len(starts),dtype=torch.bool,device=starts.device)
    for axis in range(3):
        moving=torch.abs(delta[:,axis])>=1e-12
        valid&=moving|((starts[:,axis]>=lower[axis])&(starts[:,axis]<upper[axis]))
        a=torch.zeros_like(enter);b=torch.zeros_like(enter)
        a[moving]=(lower[axis]-starts[moving,axis])/delta[moving,axis]
        b[moving]=(upper[axis]-starts[moving,axis])/delta[moving,axis]
        enter[moving]=torch.maximum(enter[moving],torch.minimum(a[moving],b[moving]))
        leave[moving]=torch.minimum(leave[moving],torch.maximum(a[moving],b[moving]))
    valid&=enter<=leave
    starts,delta,enter,leave,world_ids=(value[valid] for value in (starts,delta,enter,leave,world_ids))
    if not len(starts):return visited.reshape(worlds,*shape)
    eps=torch.minimum(torch.full_like(enter,1e-8),torch.clamp(leave-enter,min=0)/4)
    p=torch.clamp(starts+(enter+eps)[:,None]*delta,min=lower+1e-10,max=upper-1e-10)
    q=torch.clamp(starts+(leave-eps)[:,None]*delta,min=lower+1e-10,max=upper-1e-10)
    cell=torch.floor((p-lower)/spec.resolution).to(torch.long)
    last=torch.floor((q-lower)/spec.resolution).to(torch.long)
    direction=q-p;step=torch.sign(direction).to(torch.long)
    t_next=torch.full_like(p,float('inf'));t_delta=torch.full_like(p,float('inf'))
    for axis in range(3):
        moving=step[:,axis]!=0
        boundary=lower[axis]+(cell[moving,axis]+(step[moving,axis]>0))*spec.resolution
        t_next[moving,axis]=(boundary-p[moving,axis])/direction[moving,axis]
        t_delta[moving,axis]=spec.resolution/torch.abs(direction[moving,axis])
    remaining=torch.abs(last-cell).sum(1)+2
    yz=shape[1]*shape[2];z=shape[2]
    while len(cell):
        inside=((cell>=0)&(cell<torch.as_tensor(shape,device=cell.device))).all(1)
        index=world_ids[inside]*volume+cell[inside,0]*yz+cell[inside,1]*z+cell[inside,2]
        visited[index]=True;remaining-=1
        active=inside&(cell!=last).any(1)&(remaining>0)
        cell,last,step,world_ids=(value[active] for value in (cell,last,step,world_ids))
        t_next,t_delta,remaining=(value[active] for value in (t_next,t_delta,remaining))
        if len(cell):
            axes=t_next<=t_next.min(1,keepdim=True).values+1e-12
            cell+=axes*step;t_next[axes]+=t_delta[axes]
    return visited.reshape(worlds,*shape)


def depth_update_masks_batched(spec,depths,positions,quaternions,camera,kind,stride,device=None):
    """Return per-world FREE and OCCUPIED update masks plus valid-ray counts."""
    worlds=len(depths)
    starts,ends,hits,world_ids=project_depth_rays_batched(
        depths,positions,quaternions,camera,kind,stride,device)
    free=ray_cells_mask_batched(spec,starts,ends,world_ids,worlds,device=starts.device)
    occupied=torch.zeros_like(free)
    indices=torch.floor((ends[hits]-torch.as_tensor(spec.origin,dtype=torch.float64,
        device=ends.device))/spec.resolution).to(torch.long)
    hit_worlds=world_ids[hits]
    shape=torch.as_tensor(spec.shape,device=ends.device)
    inside=((indices>=0)&(indices<shape)).all(1)
    if inside.any():occupied[hit_worlds[inside],indices[inside,0],indices[inside,1],indices[inside,2]]=True
    free&=~occupied
    counts=torch.bincount(world_ids,minlength=worlds)
    return free.cpu().numpy(),occupied.cpu().numpy(),counts.cpu().numpy()


def _virtual_view_rays(poses,camera,stride,device):
    if type(stride) is not int or stride<1:raise ValueError('positive integer stride required')
    poses=tuple(poses);groups=len(poses)
    if not groups:return (torch.empty((0,3),dtype=torch.float64,device=device),)*2+(torch.empty(0,dtype=torch.long,device=device),)
    positions=torch.as_tensor([p.position_m for p in poses],dtype=torch.float64,device=device)
    yaws=torch.as_tensor([p.yaw_rad for p in poses],dtype=torch.float64,device=device)
    quaternions=torch.stack((torch.cos(yaws/2),torch.zeros_like(yaws),torch.zeros_like(yaws),torch.sin(yaws/2)),1)
    rotations=_rotation_wxyz(quaternions).to(positions.device)
    forward=torch.as_tensor(camera['forward_axis_body'],dtype=torch.float64,device=positions.device)
    up=torch.as_tensor(camera['up_axis_body'],dtype=torch.float64,device=positions.device)
    mount=torch.as_tensor(camera['mount_position_body_m'],dtype=torch.float64,device=positions.device)
    forward=forward/torch.linalg.vector_norm(forward);up=up/torch.linalg.vector_norm(up)
    right=torch.linalg.cross(forward,up)
    rows=torch.arange(0,int(camera['height']),stride,dtype=torch.float64,device=positions.device)
    cols=torch.arange(0,int(camera['width']),stride,dtype=torch.float64,device=positions.device)
    v,u=torch.meshgrid(rows,cols,indexing='ij');u=u.reshape(-1);v=v.reshape(-1)
    fx,fy,cx,cy=(float(camera[k]) for k in ('fx','fy','cx','cy'))
    base=(forward[None,:]+((u-cx)/fx)[:,None]*right[None,:]-((v-cy)/fy)[:,None]*up[None,:])
    per_pose=len(base);group_ids=torch.arange(groups,device=positions.device).repeat_interleave(per_pose)
    rays=base.repeat(groups,1);rotations=rotations[group_ids]
    world_rays=torch.bmm(rotations,rays[:,:,None]).squeeze(2)
    camera_positions=positions[group_ids]+torch.matmul(rotations,mount)
    near,far=float(camera['min_depth_m']),float(camera['max_depth_m'])
    return camera_positions+near*world_rays,camera_positions+far*world_rays,group_ids


def first_unknown_cells_many_torch(snapshot,poses,camera,stride=80,device=None):
    """Predict first unknown cell for many virtual views in one device batch."""
    poses=tuple(poses)
    if not poses:return ()
    starts,ends,group_ids=_virtual_view_rays(poses,camera,stride,device)
    original_groups=group_ids.clone();ray_ids=torch.arange(len(starts),device=starts.device)
    first=torch.full((len(starts),3),-1,dtype=torch.long,device=starts.device)
    lower=torch.as_tensor(snapshot.spec.origin,dtype=torch.float64,device=starts.device)
    shape=torch.as_tensor(snapshot.spec.shape,dtype=torch.long,device=starts.device)
    upper=lower+shape*snapshot.spec.resolution;delta=ends-starts
    enter=torch.zeros(len(starts),dtype=torch.float64,device=starts.device);leave=torch.ones_like(enter)
    valid=torch.ones(len(starts),dtype=torch.bool,device=starts.device)
    for axis in range(3):
        moving=torch.abs(delta[:,axis])>=1e-12
        valid&=moving|((starts[:,axis]>=lower[axis])&(starts[:,axis]<upper[axis]))
        a=torch.zeros_like(enter);b=torch.zeros_like(enter)
        a[moving]=(lower[axis]-starts[moving,axis])/delta[moving,axis]
        b[moving]=(upper[axis]-starts[moving,axis])/delta[moving,axis]
        enter[moving]=torch.maximum(enter[moving],torch.minimum(a[moving],b[moving]))
        leave[moving]=torch.minimum(leave[moving],torch.maximum(a[moving],b[moving]))
    valid&=enter<=leave
    starts,delta,enter,leave,ray_ids=(value[valid] for value in (starts,delta,enter,leave,ray_ids))
    if len(starts):
        eps=torch.minimum(torch.full_like(enter,1e-8),torch.clamp(leave-enter,min=0)/4)
        p=torch.clamp(starts+(enter+eps)[:,None]*delta,min=lower+1e-10,max=upper-1e-10)
        q=torch.clamp(starts+(leave-eps)[:,None]*delta,min=lower+1e-10,max=upper-1e-10)
        cell=torch.floor((p-lower)/snapshot.spec.resolution).to(torch.long)
        last=torch.floor((q-lower)/snapshot.spec.resolution).to(torch.long)
        direction=q-p;step=torch.sign(direction).to(torch.long)
        t_next=torch.full_like(p,float('inf'));t_delta=torch.full_like(p,float('inf'))
        for axis in range(3):
            moving=step[:,axis]!=0
            boundary=lower[axis]+(cell[moving,axis]+(step[moving,axis]>0))*snapshot.spec.resolution
            t_next[moving,axis]=(boundary-p[moving,axis])/direction[moving,axis]
            t_delta[moving,axis]=snapshot.spec.resolution/torch.abs(direction[moving,axis])
        remaining=torch.abs(last-cell).sum(1)+2
        state=torch.as_tensor(snapshot.state,dtype=torch.int8,device=starts.device)
        while len(cell):
            inside=((cell>=0)&(cell<shape)).all(1)
            values=torch.ones(len(cell),dtype=torch.int8,device=cell.device)
            values[inside]=state[cell[inside,0],cell[inside,1],cell[inside,2]]
            unknown=inside&(values==-1);first[ray_ids[unknown]]=cell[unknown]
            remaining-=1
            active=inside&(values!=-1)&(values!=1)&(cell!=last).any(1)&(remaining>0)
            ray_ids=ray_ids[active];cell,last,step=(value[active] for value in (cell,last,step))
            t_next,t_delta,remaining=(value[active] for value in (t_next,t_delta,remaining))
            if len(cell):
                axes=t_next<=t_next.min(1,keepdim=True).values+1e-12
                cell+=axes*step;t_next[axes]+=t_delta[axes]
    first=first.cpu().numpy();groups=original_groups.cpu().numpy();result=[set() for _ in poses]
    for cell,group in zip(first,groups):
        if cell[0]>=0:result[int(group)].add(tuple(int(v) for v in cell))
    return tuple(result)
