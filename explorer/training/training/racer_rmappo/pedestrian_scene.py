"""Kinematic upright pedestrian cylinders; truth is used by sensor/reward only.

Analytic collisions terminate the episode; this is not a contact-force human
model. Optional USD cylinders are visual proxies and never static map meshes.
"""
import math
import numpy as np
import torch


def cylinder_hit(origin, direction, center, radius, height):
    """First nonnegative intersection with a closed vertical cylinder."""
    delta = origin-center
    a = direction[...,:2].square().sum(-1)
    b = (delta[...,:2]*direction[...,:2]).sum(-1)
    c = delta[...,:2].square().sum(-1)-radius**2
    disc = b*b-a*c
    root = disc.clamp_min(0).sqrt()
    near = (-b-root)/a.clamp_min(1e-12)
    far = (-b+root)/a.clamp_min(1e-12)
    parallel = a < 1e-12
    near = torch.where(parallel, torch.full_like(near,-torch.inf),near)
    far = torch.where(parallel, torch.full_like(far,torch.inf),far)
    dz = direction[...,2]
    z0 = (-height/2-delta[...,2])/torch.where(dz.abs()<1e-12,torch.ones_like(dz),dz)
    z1 = (height/2-delta[...,2])/torch.where(dz.abs()<1e-12,torch.ones_like(dz),dz)
    znear, zfar = torch.minimum(z0,z1),torch.maximum(z0,z1)
    znear = torch.where(dz.abs()<1e-12,torch.full_like(znear,-torch.inf),znear)
    zfar = torch.where(dz.abs()<1e-12,torch.full_like(zfar,torch.inf),zfar)
    start = torch.maximum(near,znear).clamp_min(0)
    end = torch.minimum(far,zfar)
    valid = (parallel | (disc>=0)) & ~(parallel & (c>0))
    valid &= ~((dz.abs()<1e-12)&(delta[...,2].abs()>height/2)) & (end>=start)
    return torch.where(valid,start,torch.inf)


class PedestrianScene:
    def __init__(self, settings, layouts, scene_size, spawn, *, device):
        from .gpu_scene_clearance import GpuStaticSceneClearance
        self.cfg, self.device = dict(settings), torch.device(device)
        self.worlds, self.count = len(layouts),int(settings['count'])
        rng = np.random.default_rng(settings['seed'])
        bases=[];directions=[];speeds=[];phases=[]
        # Validate the entire path against static scene geometry and spawn area.
        for w,layout in enumerate(layouts):
            clearance=GpuStaticSceneClearance([layout],[2*settings['radius_m'],2*settings['radius_m'],settings['height_m']],device='cpu')
            wb=[];wd=[];ws=[];wp=[]
            for _ in range(self.count):
                for attempt in range(2000):
                    inset=settings['path_half_length_m']+settings['radius_m']+1.
                    p=rng.uniform(-np.asarray(scene_size[:2])/2+inset,np.asarray(scene_size[:2])/2-inset)
                    angle=rng.uniform(-math.pi,math.pi);d=np.array([math.cos(angle),math.sin(angle),0.])
                    base=np.array([*p,settings['height_m']/2])
                    offsets=np.linspace(-settings['path_half_length_m'],settings['path_half_length_m'],81)
                    points=torch.tensor(base+offsets[:,None]*d,dtype=torch.float32)[None]
                    safe=(not layout or bool((clearance.surface_gap(points)>.25).all()))
                    safe &= bool((torch.cdist(points[...,:2],torch.as_tensor(spawn,dtype=torch.float32)[None,:,:2])>4.).all())
                    if safe:break
                else:raise ValueError(f'cannot place pedestrian path in world {w}')
                wb.append(base);wd.append(d);ws.append(rng.uniform(*settings['speed_mps']));wp.append(rng.uniform(0,4*settings['path_half_length_m']))
            bases.append(wb);directions.append(wd);speeds.append(ws);phases.append(wp)
        self.base=torch.tensor(np.asarray(bases),device=device,dtype=torch.float32)
        self.direction=torch.tensor(np.asarray(directions),device=device,dtype=torch.float32)
        self.speed=torch.tensor(np.asarray(speeds),device=device,dtype=torch.float32)
        self.phase=torch.tensor(np.asarray(phases),device=device,dtype=torch.float32)
        self.visual_ops=[]

    def state_at(self, times, worlds=None):
        """times [W,T] -> position/velocity [W,T,K,3], episode-relative clock."""
        w=torch.arange(self.worlds,device=self.device) if worlds is None else worlds
        length=self.cfg['path_half_length_m']
        x=torch.remainder(times[...,None]*self.speed[w,None]+self.phase[w,None],4*length)
        offset=torch.where(x<2*length,x-length,3*length-x)
        sign=torch.where(x<2*length,1.,-1.)
        return (self.base[w,None]+offset[...,None]*self.direction[w,None],
                sign[...,None]*self.speed[w,None,:,None]*self.direction[w,None])

    def raycast(self, starts, directions, times, worlds):
        centers,_=self.state_at(times,worlds)
        result=torch.full(starts.shape[:-1],torch.inf,device=self.device)
        for k in range(self.count):
            hit=cylinder_hit(starts,directions,centers[:,None,:,k],self.cfg['radius_m'],self.cfg['height_m'])
            result=torch.minimum(result,hit)
        return result

    def collision(self, before, after, start_time, dt, dimensions):
        p0,_=self.state_at(start_time[:,None]);p1,_=self.state_at((start_time+dt)[:,None])
        delta0=before[:,:,None,:3]-p0[:,0,None]
        delta1=after[:,:,None,:3]-p1[:,0,None]
        body_radius=math.sqrt(sum(float(d)**2 for d in dimensions))/2
        # Sphere envelope covers body attitude. Tiny extra margin covers a
        # path reversal within this physics interval (linear sweep otherwise).
        radius=self.cfg['radius_m']+body_radius+float(self.cfg['speed_mps'][1])*dt
        hit=cylinder_hit(delta0,delta1-delta0,torch.zeros_like(delta0),radius,self.cfg['height_m']+2*body_radius)
        return (hit<=1).any(-1)

    def risks(self, state, now, command_world, dimensions):
        p,v=self.state_at(now[:,None]);p=p[:,0];v=v[:,0]
        relative=p[:,None]-state[:,:,None,:3]
        body_radius=math.sqrt(sum(float(d)**2 for d in dimensions))/2
        radius=self.cfg['radius_m']+body_radius
        height=self.cfg['height_m']+2*body_radius
        q=torch.stack((relative[...,:2].norm(dim=-1)-radius,relative[...,2].abs()-height/2),-1)
        gap=q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0)
        near=(1-gap/self.cfg['safe_margin_m']).clamp(0,1).square().amax(-1)
        ttc=cylinder_hit(relative,v[:,None]-command_world[:,:,None],torch.zeros_like(relative),
                         radius+self.cfg['safe_margin_m'],height+2*self.cfg['safe_margin_m'])
        risk=torch.where(ttc<=self.cfg['prediction_horizon_s'],torch.exp(-ttc),0.).amax(-1)
        return near,risk,gap.amin(-1)

    def attach_visuals(self, origins):
        from omni.isaac.core.utils.stage import get_current_stage
        from pxr import UsdGeom, Gf
        self.visual_origins=origins.detach().cpu()
        stage=get_current_stage()
        for w in range(self.worlds):
            row=[]
            for k in range(self.count):
                cylinder=UsdGeom.Cylinder.Define(stage,f'/World/Pedestrians/w{w}_p{k}')
                cylinder.CreateRadiusAttr(self.cfg['radius_m']);cylinder.CreateHeightAttr(self.cfg['height_m'])
                cylinder.CreateAxisAttr('Z');cylinder.CreateDisplayColorAttr([Gf.Vec3f(.9,.35,.12)])
                row.append(UsdGeom.Xformable(cylinder).AddTranslateOp())
            self.visual_ops.append(row)

    def render(self, now):
        if not self.visual_ops:return
        from pxr import Gf
        p,_=self.state_at(now[:,None]);p=p[:,0].cpu()+self.visual_origins[:,None]
        for w,row in enumerate(self.visual_ops):
            for k,op in enumerate(row):op.Set(Gf.Vec3d(*p[w,k].tolist()))
