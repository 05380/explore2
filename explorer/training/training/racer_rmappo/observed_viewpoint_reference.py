"""Batched observed-map viewpoint references, without a motion controller.

Candidates occupy known-free body volumes with clearance from known obstacles.
Unknown voxels are visibility opportunities, never declared traversable. Spatial
frontier patches diversify sampling; this is not RACER's ROS tour optimizer.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .batched_raycast_depth import pinhole_rays_body
from .isaac_single_env import quaternion_yaw_wxyz

MODE = 'observed_viewpoint_pose_v1'
MODE_V2 = 'observed_viewpoint_pose_v2'
DEFAULTS = dict(planning_radius_m=12., position_stride_m=1., patch_size_m=3.,
    max_candidates=32, yaw_bins=8, rays_horizontal=7, rays_vertical=3,
    ray_step_m=.5, minimum_gain_voxels=2, minimum_hold_seconds=3.,
    goal_timeout_seconds=24., stagnation_seconds=8., cooldown_seconds=60.,
    reached_distance_m=.75, reached_yaw_rad=.3, progress_distance_m=.3,
    progress_volume_m3=.5, scan_yaw_increment_rad=math.pi/2, cooldown_slots=16,
    failure_radius_m=4., failure_cooldown_seconds=180., failure_slots=32,
    global_stride_m=1., global_min_distance_m=12., transfer_step_m=5.,
    boundary_reference_inset_m=1., boundary_trigger_m=1.5, outcome_gain_voxels=2.,
    destination_timeout_seconds=120., destination_stagnation_seconds=30.,
    destination_progress_m=1., destination_max_failures=3,
    destination_cooldown_seconds=180., destination_failure_radius_m=6.,
    destination_arrival_cooldown_seconds=30., transfer_minimum_hold_seconds=1.,
    transfer_reached_distance_m=1.25)


def viewpoint_reference_settings(mapping):
    cfg = dict(DEFAULTS)
    supplied = mapping.get('viewpoint_reference', {})
    if not isinstance(supplied, dict) or set(supplied)-set(cfg):
        raise ValueError('invalid viewpoint_reference fields')
    cfg.update(supplied)
    for key, value in cfg.items():
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'viewpoint_reference.{key} must be positive and finite')
    for key in ('max_candidates','yaw_bins','rays_horizontal','rays_vertical','minimum_gain_voxels','cooldown_slots','failure_slots','destination_max_failures'):
        if int(cfg[key]) != cfg[key]:
            raise ValueError(f'viewpoint_reference.{key} must be an integer')
    if not cfg['minimum_hold_seconds'] < cfg['stagnation_seconds'] <= cfg['goal_timeout_seconds']:
        raise ValueError('viewpoint reference hold/stagnation/timeout must be ordered')
    if cfg['max_candidates'] > 64 or cfg['yaw_bins'] > 16:
        raise ValueError('viewpoint reference candidate/yaw budget exceeds bounded batch')
    return cfg


def wrap_yaw(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def dilate(mask, radius, *, outside=0.):
    value = mask.float()[:, None]
    for axis in range(3):
        kernel = [1,1,1];kernel[axis] = 2*radius+1
        pad = [0]*6;pad[2*(2-axis):2*(2-axis)+2] = [radius,radius]
        value = F.max_pool3d(F.pad(value,pad,value=outside),kernel_size=kernel,stride=1)
    return value[:,0] > 0


class ObservedViewpointReference:
    def __init__(self, mapper, vehicle, *, policy_hz=10., settings=None):
        self.cfg = viewpoint_reference_settings({'viewpoint_reference':settings or {}})
        self.mapper, self.device = mapper, mapper.device
        self.worlds,self.agents = mapper.worlds,mapper.agents
        self.hz,self.res = float(policy_hz),mapper.resolution
        self.body_radius = .5*math.sqrt(sum(float(v)**2 for v in vehicle['dimensions_m']))
        self.clearance = self.body_radius+float(vehicle['obstacle_surface_clearance_m'])
        self.peer_clearance = math.hypot(*vehicle['dimensions_m'][:2])+float(vehicle['inter_drone_surface_clearance_m'])
        self.cruise = float(vehicle['cruise_speed_mps'])
        self.yaw_limit = float(vehicle['max_yaw_rate_rps'])
        shape=(self.worlds,self.agents)
        self.positions=torch.zeros(*shape,3,device=self.device)
        self.yaws=torch.zeros(shape,device=self.device)
        self.valid=torch.zeros(shape,dtype=torch.bool,device=self.device)
        self.initialized=torch.zeros_like(self.valid)
        self.regions=torch.full(shape,-1,dtype=torch.long,device=self.device)
        self.assigned_steps=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.progress_steps=torch.zeros_like(self.assigned_steps)
        self.best_distance=torch.full(shape,float('inf'),device=self.device)
        self.accumulated_volume=torch.zeros(shape,device=self.device)
        self.expected_gain=torch.zeros(shape,device=self.device)
        self.generation=torch.zeros_like(self.assigned_steps)
        self.selection_calls=torch.zeros_like(self.assigned_steps)
        self.cooldown_keys=torch.full((*shape,int(self.cfg['cooldown_slots'])),-1,dtype=torch.long,device=self.device)
        self.cooldown_until=torch.zeros_like(self.cooldown_keys)
        self.cooldown_cursor=torch.zeros_like(self.assigned_steps)
        camera=dict(mapper.camera)
        self.lidar_scorer = None
        if getattr(mapper, 'is_lidar', False):
            from .mid360_sensor import angular_grid, self_blocked
            rays = angular_grid(camera, int(self.cfg['rays_vertical']), int(self.cfg['rays_horizontal']), device=self.device).reshape(-1, 3)
            self.rays = rays[~self_blocked(rays, camera)]
            if not len(self.rays):
                raise ValueError('all teacher lidar rays are self-occluded')
            self.axial = torch.ones(len(self.rays), device=self.device)
            self.camera_min, self.camera_max = float(camera['min_range_m']), float(camera['max_range_m'])
            self.axial_depth = torch.arange(self.camera_min, self.camera_max+.001,
                                           float(self.cfg['ray_step_m']), device=self.device)
            self.mount = torch.tensor(camera['mount_position_body_m'], device=self.device)
            from .lidar_map_visibility import LidarMapVisibility
            settings = dict(camera['map_ray_scoring'])
            settings.update(rays_horizontal=int(self.cfg['rays_horizontal']),
                            rays_vertical=int(self.cfg['rays_vertical']),ray_step_m=float(self.cfg['ray_step_m']))
            self.lidar_scorer = LidarMapVisibility(mapper, settings)
        else:
            width,height=int(camera['width']),int(camera['height'])
            all_rays=pinhole_rays_body(camera,device=self.device).reshape(height,width,3)
            yy=torch.linspace(0,height-1,int(self.cfg['rays_vertical']),device=self.device).round().long()
            xx=torch.linspace(0,width-1,int(self.cfg['rays_horizontal']),device=self.device).round().long()
            self.rays=all_rays[yy[:,None],xx[None,:]].reshape(-1,3)
            forward=torch.tensor(camera['forward_axis_body'],device=self.device)
            self.axial=(self.rays*forward).sum(-1)
            self.axial_depth=torch.arange(float(camera['min_depth_m']),float(camera['max_depth_m'])+.001,
                                          float(self.cfg['ray_step_m']),device=self.device)
            self.mount=torch.tensor(camera.get('mount_position_body_m',[0.,0.,0.]),device=self.device)
            self.camera_min,self.camera_max=float(camera['min_depth_m']),float(camera['max_depth_m'])

    def reset_indices(self, ids):
        for value in (self.positions,self.yaws,self.assigned_steps,self.progress_steps,
                      self.accumulated_volume,self.expected_gain,self.generation,self.selection_calls,
                      self.cooldown_until,self.cooldown_cursor):
            value[ids]=0
        self.valid[ids]=False;self.initialized[ids]=False;self.regions[ids]=-1
        self.best_distance[ids]=float('inf');self.cooldown_keys[ids]=-1

    def _gather(self, volume, worlds, xyz):
        cells=torch.floor((xyz-self.mapper.origin_xyz)/self.res).long()
        z,y,x=self.mapper.shape_zyx
        inside=((cells>=0)&(cells<cells.new_tensor([x,y,z]))).all(-1)
        index=cells[...,0].clamp(0,x-1)+x*(cells[...,1].clamp(0,y-1)+y*cells[...,2].clamp(0,z-1))
        values=volume.reshape(self.worlds,-1)[worlds.reshape(-1,*([1]*(xyz.ndim-2))).expand_as(index),index]
        return values,inside,index

    def gain(self, positions, yaws, worlds, regions, *, return_keys=False, agents=None):
        """Unique first-unknown voxels along 3D frusta; stop at occupied/unknown."""
        if self.lidar_scorer is not None:
            return self._lidar_gain(positions,yaws,worlds,regions,return_keys=return_keys,agents=agents)
        shape=yaws.shape
        pos=positions.reshape(-1,3);yaw=yaws.reshape(-1)
        world=worlds.expand(shape).reshape(-1);region=regions.expand(shape).reshape(-1)
        c,s=torch.cos(yaw),torch.sin(yaw)
        ray=self.rays[None].expand(len(pos),-1,-1)
        direction=torch.stack((c[:,None]*ray[...,0]-s[:,None]*ray[...,1],
            s[:,None]*ray[...,0]+c[:,None]*ray[...,1],ray[...,2]),-1)
        mount=torch.stack((c*self.mount[0]-s*self.mount[1],s*self.mount[0]+c*self.mount[1],
                           self.mount[2].expand_as(c)),-1)
        radial=self.axial_depth[None,:]/self.axial[:,None]
        xyz=pos[:,None,None,:]+mount[:,None,None,:]+direction[:,:,None,:]*radial[None,:,:,None]
        state,inside,index=self._gather(self.mapper.state,world,xyz)
        free=inside&(state==0)
        prefix=torch.cat((torch.ones_like(free[...,:1]),free.cumprod(-1).bool()[...,:-1]),-1)
        seen,_,_=self._gather(self.mapper.seen_free_voxels,world,xyz)
        z,y,x=self.mapper.shape_zyx
        region_at=self.mapper.region_ids.reshape(-1)[index]
        region_ok=region_at==region[:,None,None]
        cleanup=getattr(self,'cleanup',None)
        if cleanup is not None and agents is not None:
            agent=agents.expand(shape).reshape(-1)
            region_ok|=cleanup.active[world,agent,None,None]
            region_ok&=cleanup.allow_unknown(world,index,agent)
        novel=inside&prefix&(state==-1)&~seen&region_ok
        keys=torch.where(novel,index,torch.full_like(index,-1)).flatten(1).sort(-1).values
        unique=(keys>=0)&torch.cat((torch.ones_like(keys[:,:1],dtype=torch.bool),keys[:,1:]!=keys[:,:-1]),-1)
        result=unique.sum(-1).float().reshape(shape)
        if return_keys:
            promised=torch.where(novel,index,torch.full_like(index,-1)).amax(-1)
            return result,promised.reshape(*shape,len(self.rays))
        return result

    def _lidar_gain(self, positions, yaws, worlds, regions, *, return_keys=False, agents=None):
        from .lidar_map_visibility import unique_key_count
        shape = yaws.shape
        yaw = yaws.reshape(-1)
        q = torch.zeros(len(yaw),4,device=self.device)
        q[:,0],q[:,3] = torch.cos(yaw/2),torch.sin(yaw/2)
        w = worlds.expand(shape).reshape(-1)
        keys = self.lidar_scorer.first_unknown_keys(positions.reshape(-1,3),q,w)
        safe = keys.clamp_min(0)
        region_ok = self.mapper.region_ids.flatten()[safe] == regions.expand(shape).reshape(-1,1)
        cleanup = getattr(self,'cleanup',None)
        if cleanup is not None and agents is not None:
            agent = agents.expand(shape).reshape(-1)
            region_ok |= cleanup.active[w,agent,None]
            region_ok &= cleanup.allow_unknown(w,safe,agent)
        keys = torch.where((keys>=0)&region_ok,keys,-1)
        result = unique_key_count(keys).float().reshape(shape)
        if return_keys:
            return result,keys.reshape(*shape,len(self.rays))
        return result

    def _candidate_constraint(self, xyz, worlds, agents):
        return ((xyz[...,2]>=1.5)&(xyz[...,2]<=3.5)&
            (xyz[...,:2]-self.mapper.origin_xyz[:2]>=self.clearance).all(-1)&
            (self.mapper.origin_xyz[:2]+self.mapper.size_xyz[:2]-xyz[...,:2]>=self.clearance).all(-1))

    def _key(self, positions, yaws):
        cells=torch.floor((positions-self.mapper.origin_xyz)/self.res).long()
        z,y,x=self.mapper.shape_zyx
        yaw_bin=torch.remainder(torch.round(yaws/(2*math.pi)*int(self.cfg['yaw_bins'])).long(),int(self.cfg['yaw_bins']))
        return (cells[...,0]+x*(cells[...,1]+y*cells[...,2]))*int(self.cfg['yaw_bins'])+yaw_bin

    def _geometry_safe(self, positions, states, worlds, agents):
        radius=math.ceil(self.clearance/self.res)
        v=torch.arange(-radius,radius+1,device=self.device)
        offsets=torch.stack(torch.meshgrid(v,v,v,indexing='ij'),-1).reshape(-1,3)
        cells=torch.floor((positions-self.mapper.origin_xyz)/self.res)
        centers=self.mapper.origin_xyz+(cells+.5)*self.res
        xyz=centers[:,None,:]+offsets[None]*self.res
        local,inside,_=self._gather(self.mapper.state,worlds,xyz)
        body=offsets.abs().amax(-1)<=math.ceil(self.body_radius/self.res)
        safe=(inside[:,body]&(local[:,body]==0)).all(-1)&~(local==1).any(-1)
        peers=states[worlds,:,:3]
        distance=torch.linalg.vector_norm(positions[:,None,:2]-peers[...,:2],dim=-1)
        safe&=((distance>=self.peer_clearance)|(torch.arange(self.agents,device=self.device)[None]==agents[:,None])).all(-1)
        return safe

    def _candidate_positions(self, positions, states, worlds, agents, regions):
        """Bounded local tiles; no global-map copy to CPU and no path output."""
        padding=math.ceil(self.clearance/self.res)+1
        radius=math.ceil(self.cfg['planning_radius_m']/self.res)
        half=radius+padding;side=2*half+1
        axis=torch.arange(-half,half+1,device=self.device)
        dz,dy,dx=torch.meshgrid(torch.arange(self.mapper.shape_zyx[0],device=self.device),axis,axis,indexing='ij')
        center=torch.floor((positions-self.mapper.origin_xyz)/self.res).long()
        cells=torch.stack((center[:,None,None,None,0]+dx,center[:,None,None,None,1]+dy,dz.expand(len(center),-1,-1,-1)),-1)
        xyz=self.mapper.origin_xyz+(cells+.5)*self.res
        local,inside,_=self._gather(self.mapper.state,worlds,xyz)
        free=inside&(local==0)
        body_safe=~dilate(~free,math.ceil(self.body_radius/self.res),outside=1.)
        obstacle_safe=~dilate(local==1,math.ceil(self.clearance/self.res),outside=0.)
        possible=body_safe&obstacle_safe
        distance=torch.linalg.vector_norm(xyz-positions[:,None,None,None],dim=-1)
        possible&=distance<=self.cfg['planning_radius_m']
        possible&=self._candidate_constraint(xyz,worlds,agents)
        stride=max(1,round(self.cfg['position_stride_m']/self.res))
        possible&=(cells[...,0].remainder(stride)==0)&(cells[...,1].remainder(stride)==0)
        index=cells[...,0].clamp(0,self.mapper.shape_zyx[2]-1)+self.mapper.shape_zyx[2]*(
            cells[...,1].clamp(0,self.mapper.shape_zyx[1]-1)+self.mapper.shape_zyx[1]*cells[...,2])
        region_ok=self.mapper.region_ids.reshape(-1)[index]==regions[:,None,None,None]
        cleanup=getattr(self,'cleanup',None)
        if cleanup is not None:
            active=cleanup.active[worlds,agents]
            region_ok|=active[:,None,None,None]
            box=cleanup.job_bounds[worlds,agents]
            near=((xyz[...,:2]>=box[:,None,None,None,:2]-self.camera_max)&
                  (xyz[...,:2]<=box[:,None,None,None,3:5]+self.camera_max)).all(-1)
            region_ok&=~active[:,None,None,None]|near
        possible&=region_ok
        # Select positions near real observed frontiers, not their average.
        unknown=local==-1
        if cleanup is not None:unknown&=cleanup.allow_unknown(worlds,index,agents)
        adjacent=dilate(unknown,1)&free
        heat=F.avg_pool3d(F.pad(adjacent.float()[:,None],(7,7,7,7,1,1)),(3,15,15),stride=1)[:,0]
        score=heat/(1.+distance/self.cruise)
        score=torch.where(possible&(heat>0),score,torch.full_like(score,-1.))
        # One representative per spatial patch/height retains several directions.
        patch=max(1,round(self.cfg['patch_size_m']/self.res));tiles=math.ceil(side/patch)
        tile=((dx+half)//patch+tiles*((dy+half)//patch+tiles*dz)).flatten()
        slots=tiles*tiles*self.mapper.shape_zyx[0]
        tile_scores=torch.full((len(worlds),slots),-1.,device=self.device)
        tile_scores.scatter_reduce_(1,tile[None].expand(len(worlds),-1),score.flatten(1),reduce='amax',include_self=True)
        matched=(score.flatten(1)==tile_scores.gather(1,tile[None].expand(len(worlds),-1)))&(score.flatten(1)>=0)
        linear=torch.arange(tile.numel(),device=self.device)[None].expand(len(worlds),-1)
        choices=torch.full((len(worlds),slots),tile.numel(),dtype=torch.long,device=self.device)
        choices.scatter_reduce_(1,tile[None].expand(len(worlds),-1),torch.where(matched,linear,tile.numel()),reduce='amin',include_self=True)
        k=min(int(self.cfg['max_candidates']),slots)
        top=tile_scores.topk(k,dim=1).indices
        chosen=choices.gather(1,top).clamp_max(tile.numel()-1)
        candidates=xyz.flatten(1,3).gather(1,chosen[...,None].expand(-1,-1,3))
        eligible=tile_scores.gather(1,top)>=0
        # A known-free center-line connection filters occluded/rear-room targets.
        fractions=torch.linspace(0.,1.,2*radius+1,device=self.device)
        line=positions[:,None,None,:]+fractions[None,None,:,None]*(candidates-positions[:,None])[:,:,None,:]
        line_state,line_inside,_=self._gather(self.mapper.state,worlds,line)
        eligible&=(line_inside&(line_state==0)).all(-1)
        # Avoid assigning a goal within the current teammate's required hull gap.
        peer=states[worlds,:,:3]
        peer_dist=torch.linalg.vector_norm(candidates[:,:,None,:2]-peer[:,None,:,:2],dim=-1)
        self_mask=torch.arange(self.agents,device=self.device)[None,None,:]==agents[:,None,None]
        eligible&=((peer_dist>=self.peer_clearance)|self_mask).all(-1)
        return candidates,eligible

    def update(self, states, active_regions, steps, *, world_mask=None):
        steps=steps[:,None].expand(self.worlds,self.agents)
        current_yaw=quaternion_yaw_wxyz(states[...,3:7])
        elapsed=(steps-self.assigned_steps)/self.hz
        distance=torch.linalg.vector_norm(states[...,:3]-self.positions,dim=-1)
        progress=(distance<self.best_distance-self.cfg['progress_distance_m'])|(self.accumulated_volume>=self.cfg['progress_volume_m3'])
        if world_mask is not None:progress&=world_mask[:,None]
        self.progress_steps=torch.where(progress,steps,self.progress_steps)
        self.best_distance=torch.where(progress,distance,self.best_distance)
        self.accumulated_volume=torch.where(progress,torch.zeros_like(self.accumulated_volume),self.accumulated_volume)
        reached=(distance<=self.cfg['reached_distance_m'])&(wrap_yaw(self.yaws-current_yaw).abs()<=self.cfg['reached_yaw_rad'])
        held=elapsed>=self.cfg['minimum_hold_seconds']
        world_index=torch.arange(self.worlds,device=self.device)[:,None].expand_as(self.regions)
        gain=self.gain(self.positions,self.yaws,world_index,active_regions)
        agent_index=torch.arange(self.agents,device=self.device)[None].expand_as(self.regions)
        safe=self._geometry_safe(self.positions.flatten(0,1),states,world_index.flatten(),agent_index.flatten()).reshape_as(self.valid)
        invalid=~safe
        replace=~self.initialized|(self.regions!=active_regions)|(
            self.valid&(invalid|((reached|(gain<self.cfg['minimum_gain_voxels'])|
            ((steps-self.progress_steps)/self.hz>=self.cfg['stagnation_seconds'])|
            (elapsed>=self.cfg['goal_timeout_seconds']))&held)))|(~self.valid&held)
        if world_mask is not None:replace&=world_mask[:,None]
        rows=torch.nonzero(replace,as_tuple=False)
        if not len(rows):return False
        w,a=rows.unbind(-1);t=steps[w,a]
        old_valid=self.valid[w,a]
        cursor=self.cooldown_cursor[w,a]%int(self.cfg['cooldown_slots'])
        self.cooldown_keys[w,a,cursor]=torch.where(old_valid,self._key(self.positions[w,a],self.yaws[w,a]),-1)
        self.cooldown_until[w,a,cursor]=t+round(self.cfg['cooldown_seconds']*self.hz)
        self.cooldown_cursor[w,a]+=old_valid.long()
        candidates,eligible=self._candidate_positions(states[w,a,:3],states,w,a,active_regions[w,a])
        yaw_values=torch.arange(int(self.cfg['yaw_bins']),device=self.device)*2*math.pi/int(self.cfg['yaw_bins'])
        yaws=yaw_values[None,None,:].expand(len(rows),candidates.shape[1],-1)
        poses=candidates[:,:,None,:].expand(-1,-1,len(yaw_values),-1)
        gains=[]
        for start in range(0,candidates.shape[1],4):
            gains.append(self.gain(poses[:,start:start+4],yaws[:,start:start+4],w[:,None,None],active_regions[w,a,None,None]))
        gain=torch.cat(gains,1)
        cost=1.+torch.linalg.vector_norm(candidates-states[w,a,None,:3],dim=-1)[:,:,None]/self.cruise
        cost=cost+wrap_yaw(yaws-current_yaw[w,a,None,None]).abs()/self.yaw_limit
        keys=self._key(poses,yaws)
        cooling=((keys[...,None]==self.cooldown_keys[w,a,None,None,:])&
                 (t[:,None,None,None]<self.cooldown_until[w,a,None,None,:])).any(-1)
        score=torch.where(eligible[:,:,None]&~cooling&(gain>=self.cfg['minimum_gain_voxels']),gain/cost,-1.)
        best=score.flatten(1).argmax(-1);valid=score.flatten(1).amax(-1)>0
        selected=poses.flatten(1,2)[torch.arange(len(rows),device=self.device),best]
        selected_yaw=yaws.flatten(1)[torch.arange(len(rows),device=self.device),best]
        fallback_yaw=torch.where(self.initialized[w,a],self.yaws[w,a],current_yaw[w,a])+self.cfg['scan_yaw_increment_rad']
        self.positions[w,a]=torch.where(valid[:,None],selected,states[w,a,:3])
        self.yaws[w,a]=wrap_yaw(torch.where(valid,selected_yaw,fallback_yaw))
        self.valid[w,a]=valid;self.initialized[w,a]=True;self.regions[w,a]=active_regions[w,a]
        self.assigned_steps[w,a]=t;self.progress_steps[w,a]=t
        self.best_distance[w,a]=torch.linalg.vector_norm(self.positions[w,a]-states[w,a,:3],dim=-1)
        self.accumulated_volume[w,a]=0
        self.expected_gain[w,a]=torch.where(valid,gain.flatten(1)[torch.arange(len(rows),device=self.device),best],0.)
        self.generation[w,a]+=1;self.selection_calls[w,a]+=1
        return True


class ObservedViewpointReferenceV2(ObservedViewpointReference):
    """Outcome-aware views, connected frontier transfers and inward recovery.

    kind: 0 scan, 1 observation pose, 2 frontier transfer, 3 inward recovery.
    Every position remains a soft task reference for the learned velocity actor.
    """
    def __init__(self, *args, flight_bounds=None, **kwargs):
        super().__init__(*args, **kwargs)
        if flight_bounds is None:
            flight_bounds=(self.mapper.origin_xyz+self.clearance,
                           self.mapper.origin_xyz+self.mapper.size_xyz-self.clearance)
        self.flight_lower=torch.as_tensor(flight_bounds[0],device=self.device,dtype=torch.float32).clone()
        self.flight_upper=torch.as_tensor(flight_bounds[1],device=self.device,dtype=torch.float32).clone()
        self.reference_lower=self.flight_lower.clone();self.reference_upper=self.flight_upper.clone()
        self.reference_lower[:2]+=self.cfg['boundary_reference_inset_m']
        self.reference_upper[:2]-=self.cfg['boundary_reference_inset_m']
        self.reference_lower[2]=max(float(self.flight_lower[2])+.25,1.5)
        self.reference_upper[2]=min(float(self.flight_upper[2])-.25,3.5)
        shape=(self.worlds,self.agents)
        self.kind=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.failure_centers=torch.zeros(*shape,int(self.cfg['failure_slots']),3,device=self.device)
        self.failure_until=torch.zeros(*shape,int(self.cfg['failure_slots']),dtype=torch.long,device=self.device)
        self.failure_cursor=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.promised_cells=torch.full((*shape,len(self.rays)),-1,dtype=torch.long,device=self.device)
        self.realized_gain=torch.zeros(shape,device=self.device)
        self.destination=torch.zeros(*shape,3,device=self.device)
        self.destination_valid=torch.zeros(shape,dtype=torch.bool,device=self.device)
        self.current_steps=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.failed_assignments=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.transfer_assignments=torch.zeros_like(self.failed_assignments)

    @property
    def motion_valid(self):
        return self.kind>0

    def reset_indices(self, ids):
        super().reset_indices(ids)
        for value in (self.kind,self.failure_centers,self.failure_until,self.failure_cursor,
                      self.realized_gain,self.destination,self.destination_valid,self.current_steps,
                      self.failed_assignments,self.transfer_assignments):
            value[ids]=0
        self.promised_cells[ids]=-1

    def _candidate_constraint(self, xyz, worlds, agents):
        good=((xyz>=self.reference_lower)&(xyz<=self.reference_upper)).all(-1)
        active=self.current_steps[worlds,agents,None]<self.failure_until[worlds,agents]
        if bool(active.any()):
            # Ignore yaw and altitude: a failed neighborhood is not a new target
            # just because a different height or heading is proposed there.
            xy=xyz[:,0,...,:2]
            delta=xy[...,None,:]-self.failure_centers[worlds,agents,None,None,:,:2]
            failed=((delta.square().sum(-1)<self.cfg['failure_radius_m']**2)&active[:,None,None]).any(-1)
            good&=~failed[:,None]
        return good

    def _geometry_safe(self, positions, states, worlds, agents):
        return (super()._geometry_safe(positions,states,worlds,agents)&
                ((positions>=self.reference_lower)&(positions<=self.reference_upper)).all(-1))

    def _realized(self):
        world=torch.arange(self.worlds,device=self.device)[:,None,None]
        # Each predicted voxel counts once even when several sparse rays agree.
        keys=self.promised_cells.sort(-1).values
        unique=(keys>=0)&torch.cat((torch.ones_like(keys[...,:1],dtype=torch.bool),keys[...,1:]!=keys[...,:-1]),-1)
        observed=self.mapper.seen_free_voxels.reshape(self.worlds,-1)[world,keys.clamp_min(0)]
        return (unique&observed).sum(-1).float()

    # V3 overrides these lifecycle hooks. Legacy V2 behavior is preserved.
    route_details_enabled = False

    def _prepare_destination(self, states, active_regions, time, world_mask):
        empty=torch.zeros_like(self.valid)
        return empty,empty

    def _held(self, elapsed):
        return elapsed>=self.cfg['minimum_hold_seconds']

    def _reached(self, distance):
        return distance<=self.cfg['reached_distance_m']

    def _record_failure(self, worlds, agents, time):
        slot=self.failure_cursor[worlds,agents]%int(self.cfg['failure_slots'])
        self.failure_centers[worlds,agents,slot]=self.positions[worlds,agents]
        self.failure_until[worlds,agents,slot]=time[worlds,agents]+round(self.cfg['failure_cooldown_seconds']*self.hz)
        self.failure_cursor[worlds,agents]+=1;self.failed_assignments[worlds,agents]+=1

    def _transfer_target_failures(self, world, agent):
        active=self.failure_until[world,agent]>self.current_steps[world,agent]
        return self.failure_centers[world,agent,active].cpu().numpy()

    def _accept_route_result(self, world, agent, result):
        return result

    def _transfer_target_exclusions(self, world, agent):
        return ()

    def _need_transfer(self, failed, boundary, worlds, agents, valid):
        return failed|boundary|self.destination_valid[worlds,agents]|~valid

    def _after_selection(self, worlds, agents, kind):
        pass

    def _transfer_references(self, states, worlds, agents, regions):
        from .frontier_transfer_reference import transfer_reference
        # All expensive depth/map/frontier/inflation operations stay on device.
        # Only an already inflated 2-D slice and its heat map enter graph search.
        local=self.mapper.state[worlds]
        physical=(~dilate(local!=0,math.ceil(self.body_radius/self.res),outside=1.)&
                  ~dilate(local==1,math.ceil(self.clearance/self.res),outside=0.))
        unknown=local==-1
        frontier=dilate(unknown,1)&(local==0)
        heat=F.avg_pool2d(frontier.sum(1).float()[:,None],9,stride=1,padding=4)[:,0]
        cleanup=getattr(self,'cleanup',None)
        if cleanup is not None:heat=cleanup.frontier_heat(local,worlds,agents)
        preferred=states[worlds,agents,2].clamp(float(self.reference_lower[2]),float(self.reference_upper[2]))
        z=torch.floor((preferred-self.mapper.origin_xyz[2])/self.res).long().clamp(0,self.mapper.shape_zyx[0]-1)
        heights=self.mapper.origin_xyz[2]+(z+.5)*self.res
        safe=physical[torch.arange(len(worlds),device=self.device),z].cpu().numpy()
        heat=heat.cpu().numpy();region_map=self.mapper.region_ids[0].cpu().numpy()
        positions=states[worlds,agents,:3].cpu().numpy();origin=self.mapper.origin_xyz.cpu().numpy()
        lower=self.reference_lower.cpu().numpy();upper=self.reference_upper.cpu().numpy()
        output=[]
        for row,(w,a,r) in enumerate(zip(worlds.tolist(),agents.tolist(),regions.tolist())):
            pos=positions[row].copy();pos[2]=float(heights[row])
            failures=self._transfer_target_failures(w,a)
            destination=(self.destination[w,a].cpu().numpy() if self.destination_valid[w,a] else None)
            result=transfer_reference(safe[row],heat[row],region_map,pos,origin=origin,resolution=self.res,
                region=(None if cleanup is not None and cleanup.active[w,a] else r),
                lower=lower,upper=upper,stride_m=self.cfg['global_stride_m'],
                lookahead_m=self.cfg['transfer_step_m'],minimum_range_m=self.cfg['global_min_distance_m'],
                destination=destination,failures=failures,failure_radius_m=self.cfg['failure_radius_m'],
                return_details=self.route_details_enabled,
                target_exclusions=self._transfer_target_exclusions(w,a))
            if cleanup is not None and cleanup.active[w,a] and (result is None or result[2]!=2):
                # No connected task-facing reference: retire/cool the patch,
                # rather than pretending an inward recovery reached the task.
                cleanup.retire(w,a,int(self.current_steps[w,a]),3)
                self.destination_valid[w,a]=False
                output.append(None)
            else:output.append(self._accept_route_result(w,a,result))
        return output

    def update(self, states, active_regions, steps, *, world_mask=None):
        incoming_steps=steps[:,None].expand_as(self.current_steps)
        if world_mask is None:self.current_steps.copy_(incoming_steps)
        else:self.current_steps[world_mask]=incoming_steps[world_mask]
        time=self.current_steps;current_yaw=quaternion_yaw_wxyz(states[...,3:7])
        force_replace,force_failed=self._prepare_destination(states,active_regions,time,world_mask)
        distance=torch.linalg.vector_norm(states[...,:3]-self.positions,dim=-1)
        realized=self._realized()
        if world_mask is None:self.realized_gain.copy_(realized)
        else:self.realized_gain[world_mask]=realized[world_mask]
        improved=distance<self.best_distance-self.cfg['progress_distance_m']
        if world_mask is not None:improved&=world_mask[:,None]
        self.progress_steps=torch.where(improved,time,self.progress_steps)
        self.best_distance=torch.where(improved,distance,self.best_distance)
        elapsed=(time-self.assigned_steps)/self.hz
        stagnant=(time-self.progress_steps)/self.hz>=self.cfg['stagnation_seconds']
        timeout=elapsed>=self.cfg['goal_timeout_seconds']
        reached=self._reached(distance)
        observed=reached&(wrap_yaw(self.yaws-current_yaw).abs()<=self.cfg['reached_yaw_rad'])
        wgrid=torch.arange(self.worlds,device=self.device)[:,None].expand_as(time)
        agrid=torch.arange(self.agents,device=self.device)[None].expand_as(time)
        safe=self._geometry_safe(self.positions.flatten(0,1),states,wgrid.flatten(),agrid.flatten()).reshape_as(self.valid)
        gain=self.gain(self.positions,self.yaws,wgrid,active_regions,agents=agrid)
        margin=torch.minimum(states[...,:2]-self.flight_lower[:2],self.flight_upper[:2]-states[...,:2]).amin(-1)
        boundary=margin<self.cfg['boundary_trigger_m']
        changed_region=self.regions!=active_regions
        replace=(~self.initialized|changed_region|
            (self.motion_valid&(~safe|((stagnant|timeout|torch.where(self.valid,observed|(gain<self.cfg['minimum_gain_voxels']),reached))&
                self._held(elapsed))))|
            (~self.motion_valid&(elapsed>=self.cfg['minimum_hold_seconds']))|
            (boundary&(self.kind<2)&(elapsed>=self.cfg['minimum_hold_seconds'])))|force_replace
        if world_mask is not None:replace&=world_mask[:,None]
        rows=torch.nonzero(replace,as_tuple=False)
        if not len(rows):return False
        w,a=rows.unbind(-1);t=time[w,a]
        failed=self.initialized[w,a]&self.motion_valid[w,a]&~changed_region[w,a]&(
            ~safe[w,a]|((stagnant[w,a]|timeout[w,a])&
            ((self.realized_gain[w,a]<self.cfg['outcome_gain_voxels'])|~reached[w,a]))|
            (self.valid[w,a]&observed[w,a]&(elapsed[w,a]>=self.cfg['minimum_hold_seconds'])&
             (self.realized_gain[w,a]<self.cfg['outcome_gain_voxels'])))|force_failed[w,a]
        # Even a successful observation briefly retires its exact pose/yaw;
        # failure additionally retires the entire horizontal neighborhood.
        old_view=self.valid[w,a]
        cursor=self.cooldown_cursor[w,a]%int(self.cfg['cooldown_slots'])
        self.cooldown_keys[w,a,cursor]=torch.where(old_view,self._key(self.positions[w,a],self.yaws[w,a]),-1)
        self.cooldown_until[w,a,cursor]=t+round(self.cfg['cooldown_seconds']*self.hz)
        self.cooldown_cursor[w,a]+=old_view.long()
        if bool(failed.any()):
            self._record_failure(w[failed],a[failed],time)
        self.destination_valid[w,a]&=~changed_region[w,a]
        arrived_global=torch.linalg.vector_norm(states[w,a,:3]-self.destination[w,a],dim=-1)<3.
        self.destination_valid[w,a]&=~arrived_global
        candidates,eligible=self._candidate_positions(states[w,a,:3],states,w,a,active_regions[w,a])
        yaw_values=torch.arange(int(self.cfg['yaw_bins']),device=self.device)*2*math.pi/int(self.cfg['yaw_bins'])
        yaws=yaw_values[None,None,:].expand(len(rows),candidates.shape[1],-1)
        poses=candidates[:,:,None,:].expand(-1,-1,len(yaw_values),-1)
        gains=[]
        for start in range(0,candidates.shape[1],4):
            gains.append(self.gain(poses[:,start:start+4],yaws[:,start:start+4],w[:,None,None],
                active_regions[w,a,None,None],agents=a[:,None,None]))
        gains=torch.cat(gains,1)
        cost=1.+torch.linalg.vector_norm(candidates-states[w,a,None,:3],dim=-1)[:,:,None]/self.cruise
        cost=cost+wrap_yaw(yaws-current_yaw[w,a,None,None]).abs()/self.yaw_limit
        keys=self._key(poses,yaws)
        cooling=((keys[...,None]==self.cooldown_keys[w,a,None,None,:])&
                 (t[:,None,None,None]<self.cooldown_until[w,a,None,None,:])).any(-1)
        score=torch.where(eligible[:,:,None]&~cooling&(gains>=self.cfg['minimum_gain_voxels']),gains/cost,-1.)
        best=score.flatten(1).argmax(-1);valid=score.flatten(1).amax(-1)>0
        index=torch.arange(len(rows),device=self.device)
        selected=poses.flatten(1,2)[index,best]
        selected_yaw=yaws.flatten(1)[index,best]
        kind=valid.long()
        need_transfer=self._need_transfer(failed,boundary[w,a],w,a,valid)
        if bool(need_transfer.any()):
            which=torch.nonzero(need_transfer,as_tuple=False).flatten()
            transfers=self._transfer_references(states,w[which],a[which],active_regions[w[which],a[which]])
            for row,result in zip(which.tolist(),transfers):
                if result is None:
                    self.destination_valid[w[row],a[row]]=False
                    continue
                point,destination,mode=result
                point=torch.as_tensor(point,device=self.device,dtype=states.dtype)
                if not bool(self._geometry_safe(point[None],states,w[row:row+1],a[row:row+1])[0]):continue
                selected[row]=point;valid[row]=False;kind[row]=mode
                selected_yaw[row]=torch.atan2(point[1]-states[w[row],a[row],1],point[0]-states[w[row],a[row],0])
                self.destination[w[row],a[row]]=torch.as_tensor(destination,device=self.device,dtype=states.dtype)
                self.destination_valid[w[row],a[row]]=mode==2
                self.transfer_assignments[w[row],a[row]]+=1
        motion=kind>0
        fallback_yaw=torch.where(self.initialized[w,a],self.yaws[w,a],current_yaw[w,a])+self.cfg['scan_yaw_increment_rad']
        self.positions[w,a]=torch.where(motion[:,None],selected,states[w,a,:3])
        self.yaws[w,a]=wrap_yaw(torch.where(motion,selected_yaw,fallback_yaw))
        self.kind[w,a]=kind;self.valid[w,a]=valid;self.initialized[w,a]=True;self.regions[w,a]=active_regions[w,a]
        self.assigned_steps[w,a]=t;self.progress_steps[w,a]=t
        self.best_distance[w,a]=torch.linalg.vector_norm(self.positions[w,a]-states[w,a,:3],dim=-1)
        self.accumulated_volume[w,a]=0
        predicted,keys=self.gain(self.positions[w,a],self.yaws[w,a],w,active_regions[w,a],return_keys=True,agents=a)
        self.expected_gain[w,a]=torch.where(valid,predicted,0.)
        self.promised_cells[w,a]=torch.where(valid[:,None],keys,-1)
        self.realized_gain[w,a]=0
        self.generation[w,a]+=1;self.selection_calls[w,a]+=1
        self._after_selection(w,a,kind)
        return True
