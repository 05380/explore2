"""Regional candidate PPO v3: causal measured execution feedback, no rule fallback."""
from types import MappingProxyType
import math
import numpy as np
from .candidate_policy import CandidateObservation,CandidateActorCritic
from .execution_feedback import RESULT_FIELDS,ACTIVE_FIELDS,GRAPH_FIELDS,result_features,active_features

SCHEMA='exploration_region_outcome_ppo_v3'
CANDIDATE_DIM=20+len(RESULT_FIELDS)
EGO_DIM=28+len(RESULT_FIELDS)+len(ACTIVE_FIELDS)+len(GRAPH_FIELDS)


class OutcomeActorCritic(CandidateActorCritic):
    def __init__(self,width=64,layers=2):
        super().__init__(width,layers,candidate_dim=CANDIDATE_DIM,ego_dim=EGO_DIM,map_channels=6,task_channels=4)
        self.policy_schema=SCHEMA


def append_execution_feedback(base,records,active,graph,*,enabled=True):
    if base.tensors['candidates'].shape[-1]!=20 or base.tensors['ego'].shape!=(28,):
        raise ValueError('regional v2 base observation required')
    for record in [*records,*([active] if active is not None else [])]:
        if (record['episode_id']!=base.batch.episode_id or record['time_s']>base.time_s+1e-8 or
                record['map_revision']>base.batch.map_revision):
            raise ValueError('noncausal or cross-episode execution feedback')
    extra=np.zeros((len(base.batch.slots),len(RESULT_FIELDS)),np.float32)
    for i,pose in enumerate(base.batch.slots):
        if pose is None:continue
        matching=[r for r in records if math.dist(r['position_m'],pose.position_m)<.6 and
            abs(math.atan2(math.sin(r['yaw_rad']-pose.yaw_rad),math.cos(r['yaw_rad']-pose.yaw_rad)))<.4]
        if matching:extra[i]=result_features(max(matching,key=lambda r:r['time_s']))
    latest=max(records,key=lambda r:r['time_s']) if records else None
    ego=np.r_[result_features(latest),active_features(active),
        [math.log1p(graph[k]) for k in ('current_connected_volume_m3','episode_new_connected_volume_m3','last_new_connected_volume_m3')]].astype(np.float32)
    if not enabled:extra[:]=0.;ego[:]=0.
    tensors=dict(base.tensors,candidates=np.concatenate([base.tensors['candidates'],extra],axis=-1),
        ego=np.r_[base.tensors['ego'],ego].astype(np.float32))
    for array in tensors.values():
        if not np.isfinite(array).all():raise ValueError('nonfinite execution feedback')
        array.setflags(write=False)
    return CandidateObservation(base.batch,base.time_s,MappingProxyType(tensors))
