"""Task-conditioned policy v2; region geometry never removes safe transit actions."""
from dataclasses import replace
from types import MappingProxyType
import numpy as np
from .candidate_policy import CandidateObservation,CandidateActorCritic,encode_observation,body_vector,MAP_SHAPE,transition_reward
from .active_observation import first_unknown_cells,first_unknown_cells_many

SCHEMA='exploration_region_candidate_ppo_v2'


class RegionActorCritic(CandidateActorCritic):
    def __init__(self,width=64,layers=2):
        super().__init__(width,layers,candidate_dim=20,ego_dim=28,map_channels=6,task_channels=4)
        self.policy_schema=SCHEMA


def encode_region_observation(snapshot,batch,state,*,grid,assignment,camera,last_assigned_novelty=0,
                              active_assignment_version=None,view_cache=None,**kwargs):
    assignment.validate(grid,snapshot.episode_id)
    # Assignment is part of frozen action identity, including same-map transfers.
    batch=replace(batch,batch_id=batch.batch_id+f':task_{assignment.version}')
    base=encode_observation(snapshot,batch,state,**kwargs)
    region_mask=grid.mask(assignment);pos=np.asarray(state['position_m']);yaw=state['yaw_rad']
    tokens=np.zeros((len(batch.slots),6),np.float32)
    distance=grid.distance(pos,assignment)
    scale=max(snapshot.spec.upper-np.asarray(snapshot.spec.origin))
    present=[(i,pose) for i,pose in enumerate(batch.slots) if pose is not None]
    predicted=first_unknown_cells_many(snapshot,[pose for _,pose in present],camera,cache=view_cache)
    for (i,pose),hits in zip(present,predicted):
        if pose.source=='task_residual_view':
            hits=set(hits)|{c for c in first_unknown_cells(snapshot,pose,camera,stride=8,cache=view_cache) if region_mask[c]}
        regional=sum(bool(region_mask[c]) for c in hits)
        d=grid.distance(np.asarray(pose.position_m),assignment)
        tokens[i]=[float(grid.point_inside(pose.position_m,assignment)),d/scale,(distance-d)/8.,
            regional/64.,regional/max(len(hits),1),float(region_mask[pose.frontier_index])]
    ids=list(assignment.task_ids);lower=grid.lower[ids].min(axis=0);upper=grid.upper[ids].max(axis=0)
    sensed_fraction=float(np.count_nonzero(snapshot.sensor_seen&region_mask)/np.count_nonzero(region_mask))
    extra=np.array([*body_vector((lower+upper)/2-pos,yaw)/scale,*(upper-lower)/scale,sensed_fraction,
        float(grid.point_inside(pos,assignment)),last_assigned_novelty/500.,float(active_assignment_version==assignment.version)],np.float32)
    center=np.array(snapshot.spec.index(pos));start=center-np.array(MAP_SHAPE)//2
    indices=np.indices(MAP_SHAPE).reshape(3,-1).T+start;valid=np.all((indices>=0)&(indices<snapshot.spec.shape),axis=1)
    patch=np.zeros(len(indices),np.float32);patch[valid]=region_mask[tuple(indices[valid].T)]
    tensors=dict(base.tensors,candidates=np.concatenate([base.tensors['candidates'],tokens],axis=-1),
        ego=np.r_[base.tensors['ego'],extra],map_patch=np.concatenate([base.tensors['map_patch'],patch.reshape(1,*MAP_SHAPE)]),
        task_map=grid.observed_context(snapshot,assignment))
    for array in tensors.values():
        if not np.isfinite(array).all():raise ValueError('nonfinite regional observation')
        array.setflags(write=False)
    return CandidateObservation(batch,base.time_s,MappingProxyType(tensors))


def region_reward(assigned_new,total_new,elapsed_s,path_m,*,assigned_weight=1.,shared_weight=.2,**flags):
    if not 0<=assigned_new<=total_new or not np.isfinite([assigned_weight,shared_weight]).all() or min(assigned_weight,shared_weight)<0:
        raise ValueError('invalid regional reward quantities/weights')
    _,parts=transition_reward(0,elapsed_s,path_m,**flags);parts.pop('measured_information')
    parts.update(assigned_information=assigned_weight*assigned_new/500.,shared_information=shared_weight*total_new/500.)
    return sum(parts.values()),parts
