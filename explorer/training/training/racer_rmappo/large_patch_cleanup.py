"""Late, coarse unknown-patch jobs from the measured map, never scene truth.

GPU reductions reject thin height-layer gaps before a small horizontal connected
component search. Jobs reserve whole patches, including across home boundaries;
only references change. The learned actor still generates every motion command.
"""
from collections import deque
import math

import numpy as np
import torch
import torch.nn.functional as F


DEFAULTS = dict(enabled=False, version='large_unknown_xy_v1',
    start_known_fraction=.80, refresh_seconds=10., cell_size_m=2.,
    minimum_unknown_height_m=2., minimum_column_fraction=.5,
    minimum_area_m2=36., minimum_volume_m3=60., maximum_tasks=16,
    task_timeout_seconds=300., task_stagnation_seconds=45.,
    route_progress_m=1., observation_progress_m3=2.,
    failure_cooldown_seconds=180., failure_slots=16)


def cleanup_settings(mapping):
    supplied=mapping.get('large_patch_cleanup', {})
    if not isinstance(supplied,dict) or set(supplied)-set(DEFAULTS):
        raise ValueError('invalid large_patch_cleanup fields')
    cfg=dict(DEFAULTS,**supplied)
    if type(cfg['enabled']) is not bool or cfg['version']!='large_unknown_xy_v1':
        raise ValueError('invalid large_patch_cleanup version/enabled')
    for name,value in cfg.items():
        if name in ('enabled','version'):continue
        if not math.isfinite(float(value)) or float(value)<=0:
            raise ValueError(f'large_patch_cleanup.{name} must be positive and finite')
    for name in ('start_known_fraction','minimum_column_fraction'):
        if cfg[name]>1:raise ValueError(f'large_patch_cleanup.{name} exceeds one')
    for name in ('maximum_tasks','failure_slots'):
        if int(cfg[name])!=cfg[name]:raise ValueError(f'large_patch_cleanup.{name} must be integer')
    if cfg['task_stagnation_seconds']>=cfg['task_timeout_seconds']:
        raise ValueError('large_patch_cleanup stagnation must be below timeout')
    return cfg


def label_large_patches(columns, volume, z_lower, z_upper, *, cell_m, origin_xy, settings):
    """4-connected *thick-unknown* columns; a thin sheet cannot join patches."""
    columns=np.asarray(columns,bool);labels=np.full(columns.shape,-1,np.int32)
    visited=np.zeros_like(columns);patches=[]
    height,width=columns.shape
    for sy,sx in zip(*np.nonzero(columns)):
        if visited[sy,sx]:continue
        visited[sy,sx]=True;queue=deque([(sy,sx)]);cells=[]
        while queue:
            y,x=queue.popleft();cells.append((y,x))
            for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=yy<height and 0<=xx<width and columns[yy,xx] and not visited[yy,xx]:
                    visited[yy,xx]=True;queue.append((yy,xx))
        yy,xx=np.asarray(cells).T
        area=len(cells)*cell_m**2;mass=float(volume[yy,xx].sum())
        if area<settings['minimum_area_m2'] or mass<settings['minimum_volume_m3']:continue
        bounds=np.array([origin_xy[0]+xx.min()*cell_m,origin_xy[1]+yy.min()*cell_m,
            float(z_lower[yy,xx].min()),origin_xy[0]+(xx.max()+1)*cell_m,
            origin_xy[1]+(yy.max()+1)*cell_m,float(z_upper[yy,xx].max())])
        patches.append((mass,area,bounds,yy,xx))
    patches.sort(key=lambda p:p[0],reverse=True)
    output=[]
    for i,(mass,area,bounds,yy,xx) in enumerate(patches[:int(settings['maximum_tasks'])]):
        labels[yy,xx]=i;output.append((mass,area,bounds))
    return labels,output


class LargePatchCleanup:
    def __init__(self,mapper,settings,*,policy_hz=10.):
        self.mapper=mapper;self.device=mapper.device;self.cfg=cleanup_settings({'large_patch_cleanup':settings})
        self.hz=float(policy_hz);self.worlds=mapper.worlds;self.agents=mapper.agents
        self.stride=max(1,round(self.cfg['cell_size_m']/mapper.resolution))
        self.cell=self.stride*mapper.resolution
        z,y,x=mapper.shape_zyx
        if y%self.stride or x%self.stride:
            raise ValueError('cleanup coarse cells must divide horizontal map dimensions')
        self.coarse_shape=(y//self.stride,x//self.stride)
        n=int(self.cfg['maximum_tasks']);shape=(self.worlds,self.agents)
        self.labels=torch.full((self.worlds,*self.coarse_shape),-1,dtype=torch.long,device=self.device)
        self.bounds=torch.zeros(self.worlds,n,6,device=self.device)
        self.volumes=torch.zeros(self.worlds,n,device=self.device)
        self.areas=torch.zeros_like(self.volumes)
        self.known_fraction=torch.zeros(self.worlds,device=self.device)
        self.task_count=torch.zeros(self.worlds,dtype=torch.long,device=self.device)
        self.last_refresh=torch.full((self.worlds,),-100000,dtype=torch.long,device=self.device)
        self.assignment=torch.full(shape,-1,dtype=torch.long,device=self.device)
        self.job_bounds=torch.zeros(*shape,6,device=self.device)
        self.started=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.progress_steps=torch.zeros_like(self.started)
        self.best_route=torch.full(shape,float('inf'),device=self.device)
        self.volume_anchor=torch.zeros(shape,device=self.device)
        self.region=torch.full(shape,-1,dtype=torch.long,device=self.device)
        self.changed=torch.zeros(shape,dtype=torch.bool,device=self.device)
        self.retired=torch.zeros_like(self.started)
        self.finish_reason=torch.zeros_like(self.started)
        self.phase=torch.zeros_like(self.started)  # 0 none, 1 transfer, 2 observing
        slots=int(self.cfg['failure_slots'])
        self.cold_bounds=torch.zeros(*shape,slots,6,device=self.device)
        self.cold_until=torch.zeros(*shape,slots,dtype=torch.long,device=self.device)
        self.cold_cursor=torch.zeros(shape,dtype=torch.long,device=self.device)

    @property
    def active(self):return self.assignment>=0

    def reset_indices(self,ids):
        for name,value in vars(self).items():
            if not isinstance(value,torch.Tensor):continue
            if name=='agent_alive':continue  # External fault state is reset by its owner.
            if name in ('labels','assignment','region'):value[ids]=-1
            elif name=='last_refresh':value[ids]=-100000
            elif name=='best_route':value[ids]=float('inf')
            else:value[ids]=0

    def retire(self,w,a,step,reason):
        if not bool(self.active[w,a]):return
        if reason in (2,3):
            slot=int(self.cold_cursor[w,a]%self.cfg['failure_slots'])
            self.cold_bounds[w,a,slot]=self.job_bounds[w,a]
            self.cold_until[w,a,slot]=int(step)+round(self.hz*self.cfg['failure_cooldown_seconds'])
            self.cold_cursor[w,a]+=1
        self.assignment[w,a]=-1;self.phase[w,a]=0;self.region[w,a]=-1
        self.changed[w,a]=True;self.retired[w,a]+=1;self.finish_reason[w,a]=reason
        self.best_route[w,a]=float('inf')

    def note_route(self,w,a,remaining,step,*,observing=False):
        if not bool(self.active[w,a]):return
        self.phase[w,a]=2 if observing else 1
        if not observing and remaining<float(self.best_route[w,a])-self.cfg['route_progress_m']:
            self.best_route[w,a]=remaining;self.progress_steps[w,a]=int(step)

    def _cold(self,w,a,bounds,step):
        live=self.cold_until[w,a]>step
        center=(bounds[:2]+bounds[3:5])*.5
        return bool((live&((center>=self.cold_bounds[w,a,:,:2]-2.)&
                           (center<=self.cold_bounds[w,a,:,3:5]+2.)).all(-1)).any())

    def update(self,states,steps,*,world_mask=None):
        enabled=torch.ones(self.worlds,dtype=torch.bool,device=self.device) if world_mask is None else world_mask
        alive=getattr(self,'agent_alive',None)
        if alive is not None:
            for w,a in torch.nonzero(self.active&~alive,as_tuple=False).tolist():
                self.retire(w,a,int(steps[w]),1)
        age=(steps[:,None]-self.started)/self.hz
        stale=(steps[:,None]-self.progress_steps)/self.hz
        expired=self.active&enabled[:,None]&((age>=self.cfg['task_timeout_seconds'])|
                                             (stale>=self.cfg['task_stagnation_seconds']))
        for w,a in torch.nonzero(expired,as_tuple=False).tolist():self.retire(w,a,int(steps[w]),2)
        due=enabled&((steps-self.last_refresh)>=round(self.hz*self.cfg['refresh_seconds']))
        worlds=torch.nonzero(due,as_tuple=False).flatten()
        if not len(worlds):return
        unknown=self.mapper.state[worlds]==-1
        self.known_fraction[worlds]=1.-unknown.float().mean((1,2,3))
        self.last_refresh[worlds]=steps[worlds]
        late=self.known_fraction[worlds]>=self.cfg['start_known_fraction']
        for w in worlds[~late].tolist():
            self.labels[w]=-1;self.task_count[w]=0;self.volumes[w]=0;self.areas[w]=0
            for a in range(self.agents):self.retire(w,a,int(steps[w]),1)
        worlds=worlds[late];unknown=unknown[late]
        if not len(worlds):return
        # Only columns with >=2m of unknown height seed a job. A .5m residual
        # layer is deliberately ignored, even if it spans the whole map.
        thick=unknown.sum(1)*self.mapper.resolution>=self.cfg['minimum_unknown_height_m']
        coarse=F.avg_pool2d(thick.float()[:,None],self.stride,stride=self.stride)[:,0]
        volume=F.avg_pool2d((unknown.sum(1)*self.mapper.resolution)[:,None],self.stride,
                            stride=self.stride)[:,0]*self.cell**2
        zz=self.mapper.origin_xyz[2]+torch.arange(unknown.shape[1],device=self.device)*self.mapper.resolution
        low=torch.where(unknown,zz[None,:,None,None],float('inf')).amin(1)
        high=torch.where(unknown,zz[None,:,None,None]+self.mapper.resolution,-float('inf')).amax(1)
        low=-F.max_pool2d(-low[:,None],self.stride,stride=self.stride)[:,0]
        high=F.max_pool2d(high[:,None],self.stride,stride=self.stride)[:,0]
        arrays=[v.detach().cpu().numpy() for v in (coarse>=self.cfg['minimum_column_fraction'],volume,low,high)]
        origin=self.mapper.origin_xyz[:2].cpu().numpy()
        for row,w in enumerate(worlds.tolist()):
            labels,patches=label_large_patches(*(v[row] for v in arrays),cell_m=self.cell,
                origin_xy=origin,settings=self.cfg)
            self.labels[w]=torch.as_tensor(labels,device=self.device)
            self.bounds[w]=0;self.volumes[w]=0;self.areas[w]=0;self.task_count[w]=len(patches)
            for i,(mass,area,bounds) in enumerate(patches):
                self.bounds[w,i]=torch.as_tensor(bounds,device=self.device)
                self.volumes[w,i]=mass;self.areas[w,i]=area
            reserved=set()
            # Preserve a job by spatial overlap; connected-component integer IDs
            # are rebuilt and must never be treated as persistent identities.
            for a in range(self.agents):
                if alive is not None and not bool(alive[w,a]):continue
                if not bool(self.active[w,a]):continue
                old=self.job_bounds[w,a];best=None;overlap=0.
                for i in range(len(patches)):
                    if i in reserved or self._cold(w,a,self.bounds[w,i],int(steps[w])):continue
                    box=self.bounds[w,i]
                    inter=(torch.minimum(old[3:5],box[3:5])-torch.maximum(old[:2],box[:2])).clamp_min(0).prod()
                    union=(old[3:5]-old[:2]).prod()+(box[3:5]-box[:2]).prod()-inter
                    score=float(inter/union.clamp_min(.001))
                    if score>max(overlap,.1):best=i;overlap=score
                if best is None:self.retire(w,a,int(steps[w]),1);continue
                self.assignment[w,a]=best;reserved.add(best);self.job_bounds[w,a]=self.bounds[w,best]
                mass=self.volumes[w,best]
                if mass<=self.volume_anchor[w,a]-self.cfg['observation_progress_m3']:
                    self.volume_anchor[w,a]=mass;self.progress_steps[w,a]=steps[w]
            # Greedy nearest-cost auction across agents and unreserved patches.
            # The route validator may reject a job later; no unknown route is invented.
            for a in range(self.agents):
                if alive is not None and not bool(alive[w,a]):continue
                if bool(self.active[w,a]):continue
                choices=[i for i in range(len(patches)) if i not in reserved and
                         not self._cold(w,a,self.bounds[w,i],int(steps[w]))]
                if not choices:continue
                def score(i):
                    box=self.bounds[w,i];pos=states[w,a,:2]
                    delta=torch.maximum(torch.maximum(box[:2]-pos,pos-box[3:5]),torch.zeros_like(pos))
                    return float(self.volumes[w,i])/(5.+float(delta.norm()))
                i=max(choices,key=score);reserved.add(i)
                self.assignment[w,a]=i;self.job_bounds[w,a]=self.bounds[w,i]
                self.started[w,a]=steps[w];self.progress_steps[w,a]=steps[w]
                self.best_route[w,a]=float('inf');self.volume_anchor[w,a]=self.volumes[w,i]
                self.phase[w,a]=1;self.changed[w,a]=True
            for a in range(self.agents):
                if not bool(self.active[w,a]):continue
                i=int(self.assignment[w,a]);mask=self.labels[w]==i
                # Region is an intent/credit label only; task observations may
                # cross old responsibility boundaries during cleanup.
                regions=self.mapper.region_ids[0,::self.stride,::self.stride][mask]
                if regions.numel():self.region[w,a]=torch.bincount(regions).argmax()

    def allow_unknown(self,worlds,indices,agents):
        """Broadcast per-ray voxel keys into the assigned thick-patch footprint."""
        z,y,x=self.mapper.shape_zyx
        xx=indices.remainder(x)//self.stride;yy=(indices//x).remainder(y)//self.stride
        expand=[1]*(indices.ndim-1)
        w=worlds.reshape(-1,*expand);a=agents.reshape(-1,*expand)
        label=self.labels[w,yy,xx];job=self.assignment[worlds,agents].reshape(-1,*expand)
        return (job<0)|(label==job)

    def frontier_heat(self,local,worlds,agents):
        yy,xx=torch.meshgrid(torch.arange(local.shape[-2],device=self.device),
                             torch.arange(local.shape[-1],device=self.device),indexing='ij')
        labels=self.labels[worlds[:,None,None],yy[None]//self.stride,xx[None]//self.stride]
        job=self.assignment[worlds,agents]
        allowed=(job[:,None,None]<0)|(labels==job[:,None,None])
        unknown=(local==-1)&allowed[:,None]
        frontier=(F.max_pool3d(unknown.float()[:,None],3,stride=1,padding=1)[:,0]>0)&(local==0)
        return F.avg_pool2d(frontier.sum(1).float()[:,None],9,stride=1,padding=4)[:,0]

    def completion_guard(self):
        return self.active.any(-1)

    def info(self,steps):
        active=self.active
        return dict(cleanup_task_active=active.clone(),cleanup_task_id=self.assignment.clone(),
            cleanup_task_bounds=self.job_bounds.clone(),cleanup_task_phase=self.phase.clone(),
            cleanup_task_age_s=torch.where(active,(steps[:,None]-self.started)/self.hz,0.).clone(),
            cleanup_task_stagnation_s=torch.where(active,(steps[:,None]-self.progress_steps)/self.hz,0.).clone(),
            cleanup_task_remaining_route_m=torch.where(active&torch.isfinite(self.best_route),self.best_route,0.).clone(),
            cleanup_patch_count=self.task_count.clone(),cleanup_task_retired=self.retired.clone(),
            cleanup_task_finish_reason=self.finish_reason.clone())
