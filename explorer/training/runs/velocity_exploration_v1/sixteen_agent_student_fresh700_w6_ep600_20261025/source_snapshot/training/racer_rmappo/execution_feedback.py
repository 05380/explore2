"""Episode-local measurements of viewpoint execution; never changes maps/actions.

Reachability uses the same observed-map clearance graph as routing. Its novelty
is first-ever certification in this episode, not a reward or proof of coverage.
Support resolution means measured FREE, never merely a returned occupied voxel.
"""
from dataclasses import dataclass,field
import math
import numpy as np
from .exploration_mapping import FREE
from .exploration_planning import _reachable,routing_start


class ReachabilityLedger:
    def __init__(self,snapshot,safe,position,*,start_clearance_m=None,bounds=None):
        self.routing_kwargs=dict(start_clearance_m=start_clearance_m,bounds=bounds)
        self.spec,self.episode_id=snapshot.spec,snapshot.episode_id
        parents,_=_reachable(snapshot,safe,position,**self.routing_kwargs)
        self.current=set(parents);self.ever=set(parents);self.initial_count=len(parents)
        self.last_new=set();self.revision=snapshot.revision
        self.key=(snapshot.revision,self._position_key(snapshot,safe,position))

    def _position_key(self,snapshot,safe,position):
        # Recovery can change roots WITHIN one uncertified cell. A cell-only
        # cache would otherwise keep a stale empty graph after safe motion.
        return (snapshot.spec.index(position) if self.routing_kwargs['start_clearance_m'] is None
                else routing_start(snapshot,safe,position,**self.routing_kwargs))

    def update(self,snapshot,safe,position):
        if snapshot.episode_id!=self.episode_id or snapshot.spec!=self.spec:
            raise ValueError('reachability ledger episode/map mismatch')
        if snapshot.revision<self.revision:raise ValueError('stale reachability snapshot')
        key=(snapshot.revision,self._position_key(snapshot,safe,position))
        if key==self.key:return
        parents,_=_reachable(snapshot,safe,position,**self.routing_kwargs);self.current=set(parents)
        self.last_new=self.current-self.ever;self.ever.update(self.current)
        self.key,self.revision=key,snapshot.revision

    @property
    def total_new(self):return len(self.ever)-self.initial_count

    def summary(self):
        volume=self.spec.resolution**3
        return dict(current_connected_cells=len(self.current),initial_connected_cells=self.initial_count,
            episode_new_connected_cells=self.total_new,last_new_connected_cells=len(self.last_new),
            current_connected_volume_m3=len(self.current)*volume,
            episode_new_connected_volume_m3=self.total_new*volume,last_new_connected_volume_m3=len(self.last_new)*volume)


@dataclass
class ExecutionRecord:
    episode_id:str
    start_revision:int
    position_m:tuple
    yaw_rad:float
    start_time_s:float
    support_indices:tuple
    initial_new_connected:int
    rays_per_frame:int
    frames:int=0
    valid_rays:int=0
    settled_frames:int=0
    settled_valid_rays:int=0
    new_sensor_voxels:int=0
    last_frame_revision:int=field(default=-1)

    def add_frame(self,fusion,settled):
        if not fusion.accepted:return
        if fusion.revision<=max(self.start_revision,self.last_frame_revision):
            raise ValueError('execution feedback requires a fresh accepted frame')
        if not 0<=fusion.valid_rays<=self.rays_per_frame or fusion.new_sensor_voxels<0:
            raise ValueError('invalid measured fusion counts')
        self.last_frame_revision=fusion.revision;self.frames+=1
        self.valid_rays+=fusion.valid_rays;self.new_sensor_voxels+=fusion.new_sensor_voxels
        if settled:self.settled_frames+=1;self.settled_valid_rays+=fusion.valid_rays

    def summary(self,snapshot,ledger,now,reason=None):
        if snapshot.episode_id!=self.episode_id or ledger.episode_id!=self.episode_id:
            raise ValueError('execution feedback episode mismatch')
        if snapshot.revision<max(self.start_revision,self.last_frame_revision) or now<self.start_time_s:
            raise ValueError('execution feedback from future state')
        support_free=sum(snapshot.state[c]==FREE and snapshot.sensor_seen[c] for c in self.support_indices)
        newly_connected=ledger.total_new-self.initial_new_connected
        if newly_connected<0:raise ValueError('reachability ledger silently reset')
        return dict(episode_id=self.episode_id,start_map_revision=self.start_revision,map_revision=snapshot.revision,
            position_m=self.position_m,yaw_rad=self.yaw_rad,start_time_s=self.start_time_s,time_s=now,
            duration_s=now-self.start_time_s,outcome=reason,accepted_frames=self.frames,
            valid_rays=self.valid_rays,rays_per_frame=self.rays_per_frame,
            valid_ray_fraction=self.valid_rays/max(self.frames*self.rays_per_frame,1),
            settled_frames=self.settled_frames,settled_valid_rays=self.settled_valid_rays,
            settled_valid_ray_fraction=self.settled_valid_rays/max(self.settled_frames*self.rays_per_frame,1),
            new_sensor_voxels=self.new_sensor_voxels,support_indices=self.support_indices,
            support_cells_at_start=len(self.support_indices),support_cells_measured_free=int(support_free),
            resolved_free_support_fraction=support_free/max(len(self.support_indices),1),
            newly_connected_cells=newly_connected,newly_connected_volume_m3=newly_connected*snapshot.spec.resolution**3)


RESULT_FIELDS=('has_result','observed','no_valid_depth','no_map_update','interrupted',
    'execution_valid_ray_fraction','settled_valid_ray_fraction','actual_new_voxels_over_500',
    'resolved_free_support_fraction','log1p_new_connected_volume_m3','duration_over_30','has_settled_frame')
ACTIVE_FIELDS=('has_active_record','has_frame','execution_valid_ray_fraction','actual_new_voxels_over_500',
    'resolved_free_support_fraction','log1p_new_connected_volume_m3','settled_valid_ray_fraction','has_settled_frame')
GRAPH_FIELDS=('log1p_connected_volume_m3','log1p_episode_new_connected_volume_m3','log1p_latest_graph_update_volume_m3')


def result_features(record):
    if record is None:return np.zeros(len(RESULT_FIELDS),np.float32)
    reason=record['outcome']
    return np.array([1.,reason=='OBSERVED',reason=='NO_VALID_DEPTH',reason=='NO_MAP_UPDATE',
        reason not in ('OBSERVED','NO_VALID_DEPTH','NO_MAP_UPDATE'),record['valid_ray_fraction'],
        record['settled_valid_ray_fraction'],record['new_sensor_voxels']/500.,record['resolved_free_support_fraction'],
        math.log1p(record['newly_connected_volume_m3']),min(record['duration_s']/30.,1.),record['settled_frames']>0],np.float32)


def active_features(record):
    if record is None:return np.zeros(len(ACTIVE_FIELDS),np.float32)
    return np.array([1.,record['accepted_frames']>0,record['valid_ray_fraction'],record['new_sensor_voxels']/500.,
        record['resolved_free_support_fraction'],math.log1p(record['newly_connected_volume_m3']),
        record['settled_valid_ray_fraction'],record['settled_frames']>0],np.float32)
