"""Geometry-only task blocks and episode-persistent measured-information credit.

Assignments are soft responsibilities, never flight obstacles. This single-map
ledger does not implement multi-drone attribution, communication or completion.
"""
from dataclasses import dataclass
import math
import numpy as np
from .exploration_mapping import MapSpec,FREE,OCCUPIED,UNKNOWN


@dataclass(frozen=True)
class RegionAssignment:
    episode_id: str
    owner_id: str
    version: int
    task_ids: tuple[int,...]
    issued_time_s: float
    reason: str = 'INITIAL'

    def validate(self,grid,episode_id,owner_id=None):
        if self.episode_id!=episode_id or not self.owner_id or (owner_id is not None and self.owner_id!=owner_id):
            raise ValueError('assignment episode/owner mismatch')
        if (type(self.version) is not int or self.version<1 or not math.isfinite(self.issued_time_s) or self.issued_time_s<0
            or not self.task_ids or any(type(i) is not int or not 0<=i<grid.count for i in self.task_ids)
            or len(set(self.task_ids))!=len(self.task_ids)):
            raise ValueError('invalid assignment identity/blocks')


class TaskGrid:
    def __init__(self,spec:MapSpec,shape):
        self.spec=spec;self.shape=tuple(shape)
        if len(shape)!=3 or any(type(x) is not int or x<1 or n%x for n,x in zip(spec.shape,shape)):
            raise ValueError('task grid must divide voxel grid exactly')
        self.count=math.prod(shape);self.voxels_per_block=np.array(spec.shape)//shape
        self.block_size=self.voxels_per_block*spec.resolution
        indices=np.indices(spec.shape).reshape(3,-1).T
        self.voxel_task_ids=self.block_ids(indices).reshape(spec.shape)
        self.block_indices=np.indices(shape).reshape(3,-1).T
        self.lower=np.asarray(spec.origin)+self.block_indices*self.block_size
        self.upper=self.lower+self.block_size

    def block_ids(self,indices):
        raw=np.asarray(indices)
        if raw.size==0:return np.empty(0,dtype=np.int64)
        if raw.ndim!=2 or raw.shape[1]!=3 or not np.isfinite(raw).all() or not np.equal(raw,np.floor(raw)).all():
            raise ValueError('invalid voxel indices')
        if np.any(raw<0) or np.any(raw>=self.spec.shape):raise ValueError('voxel index outside task grid')
        cells=raw.astype(np.int64)//self.voxels_per_block
        return np.ravel_multi_index(cells.T,self.shape)

    def ids_in_box(self,lower,upper):
        lower,upper=np.asarray(lower,dtype=float),np.asarray(upper,dtype=float)
        if (lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite([lower,upper]).all() or
            np.any(lower>=upper) or np.any(lower<self.spec.origin) or np.any(upper>self.spec.upper)):
            raise ValueError('invalid region box')
        for p in (lower,upper):
            v=(p-self.spec.origin)/self.block_size
            if not np.allclose(v,np.rint(v),atol=1e-8,rtol=0):raise ValueError('region must align with task blocks')
        return tuple(int(i) for i in np.flatnonzero(np.all(self.lower>=lower,axis=1)&np.all(self.upper<=upper,axis=1)))

    def partition(self,owners,divisions):
        """Initial rectangular grouping using boundary geometry only; no workload oracle."""
        divisions=tuple(divisions)
        if (len(divisions)!=3 or any(type(d) is not int or d<1 or d>n for d,n in zip(divisions,self.shape))
            or math.prod(divisions)!=len(owners) or len(set(owners))!=len(owners) or any(not o for o in owners)):
            raise ValueError('invalid partition owners/divisions')
        groups=self.block_indices*np.array(divisions)//np.array(self.shape)
        owner_indices=np.ravel_multi_index(groups.T,divisions)
        return {owner:tuple(int(i) for i in np.flatnonzero(owner_indices==j)) for j,owner in enumerate(owners)}

    def mask(self,assignment):
        assignment.validate(self,assignment.episode_id)
        return np.isin(self.voxel_task_ids,assignment.task_ids)

    def distance(self,point,assignment):
        indices=list(assignment.task_ids)
        d=np.maximum(np.maximum(self.lower[indices]-point,np.asarray(point)-self.upper[indices]),0.)
        return float(np.linalg.norm(d,axis=1).min())

    def point_inside(self,point,assignment):
        idx=self.spec.index(point)
        return self.spec.contains(idx) and int(self.voxel_task_ids[idx]) in assignment.task_ids

    def observed_context(self,snapshot,assignment):
        assignment.validate(self,snapshot.episode_id)
        if snapshot.spec!=self.spec:raise ValueError('map geometry mismatch')
        result=np.zeros((4,*self.shape),np.float32)
        result[0]=np.isin(np.arange(self.count),assignment.task_ids).reshape(self.shape)
        for channel,state in enumerate((FREE,OCCUPIED,UNKNOWN),1):
            sums=np.bincount(self.voxel_task_ids.reshape(-1),weights=(snapshot.state==state).reshape(-1),minlength=self.count)
            result[channel]=(sums/math.prod(self.voxels_per_block)).reshape(self.shape)
        return result


class EpisodeInformationLedger:
    def __init__(self,snapshot,grid):
        if snapshot.spec!=grid.spec:raise ValueError('ledger map geometry mismatch')
        self.episode_id=snapshot.episode_id;self.grid=grid;self.revision=snapshot.revision
        self.seen=(snapshot.sensor_seen|snapshot.trusted_launch).copy()
        self.prior=snapshot.trusted_launch.copy();self.credited=0
        self.initial_excluded=int(np.count_nonzero(snapshot.sensor_seen&~snapshot.trusted_launch))

    def consume(self,snapshot,assignment):
        assignment.validate(self.grid,self.episode_id)
        if snapshot.episode_id!=self.episode_id or snapshot.spec!=self.grid.spec:
            raise ValueError('ledger map epoch/geometry mismatch')
        if snapshot.revision<self.revision or not np.array_equal(snapshot.trusted_launch,self.prior):
            raise ValueError('ledger revision/prior changed')
        observed=snapshot.sensor_seen|snapshot.trusted_launch
        if np.any(self.seen&~observed):raise ValueError('observation history was reset without new episode')
        indices=np.argwhere(snapshot.sensor_seen&~self.seen&~self.prior)
        ids=self.grid.block_ids(indices);assigned=int(np.isin(ids,assignment.task_ids).sum())
        self.seen|=observed;self.revision=snapshot.revision;self.credited+=len(indices)
        return dict(episode_id=self.episode_id,map_revision=snapshot.revision,assignment_version=assignment.version,
            new_sensor_voxels=len(indices),assigned_new_sensor_voxels=assigned,outside_task_new_sensor_voxels=len(indices)-assigned,
            new_voxel_indices=indices.tolist())
