"""Conservative, observed-map task completion for the fixed-task open-space course.

Every assigned cell must be sensor-observed AND currently classified. Unseen
volume, launch priors, absent candidates and elapsed time never imply success.
This strict volume protocol is deliberately not a general enclosed-building or
multi-drone assistance completion detector.
"""
from types import MappingProxyType
import math
import numpy as np
from .exploration_mapping import UNKNOWN
from .candidate_policy import CandidateObservation,CandidateActorCritic
from .outcome_policy import CANDIDATE_DIM,EGO_DIM as OUTCOME_EGO_DIM
from .task_navigation import TaskNavigationEnv

SCHEMA='exploration_task_completion_ppo_v5'
VERSION='observed_task_completion_v2'
LEGACY_VERSION='observed_task_completion_v1'
FIELDS=('observed_classified_task_fraction','completion_stable_fraction')
EGO_DIM=OUTCOME_EGO_DIM+1+len(FIELDS)


def validate_config(config):
    if (not isinstance(config,dict) or set(config)!={'version','stable_seconds','success_bonus'} or
            config['version'] not in (LEGACY_VERSION,VERSION)):
        raise ValueError('unknown task completion protocol')
    for key in ('stable_seconds','success_bonus'):
        value=config[key]
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
            raise ValueError('invalid completion '+key)
    return config


class TaskCompletionMonitor:
    def __init__(self,snapshot,mask,config):
        self.config=validate_config(config);self.episode_id=snapshot.episode_id;self.spec=snapshot.spec
        self.mask=np.array(mask,dtype=bool,copy=True)
        if self.mask.shape!=snapshot.spec.shape or not self.mask.any():raise ValueError('nonempty task mask required')
        self.mask.setflags(write=False);self.since=None;self.last_time=None;self.last_revision=snapshot.revision
        self.last_task_state=snapshot.state[self.mask].copy()
        self.status=self._counts(snapshot)
        self.status.update(arrived=False,stable_seconds=0.,complete=False,reason='NOT_ARRIVED')
        if self.config['version']==VERSION:self.status['classification_changed']=False

    def _counts(self,snapshot):
        total=int(self.mask.sum());observed=int(np.count_nonzero(self.mask&snapshot.sensor_seen))
        classified=int(np.count_nonzero(self.mask&snapshot.sensor_seen&(snapshot.state!=UNKNOWN)))
        return dict(task_cells=total,observed_cells=observed,observed_classified_cells=classified,
            unknown_cells=int(np.count_nonzero(self.mask&(snapshot.state==UNKNOWN))),
            observed_classified_fraction=classified/total)

    def update(self,snapshot,now,*,arrived,fresh):
        if snapshot.spec!=self.spec or snapshot.episode_id!=self.episode_id:raise ValueError('completion map identity mismatch')
        if (not math.isfinite(now) or snapshot.time_s>now+1e-7 or
            (self.last_time is not None and now<=self.last_time) or
            (self.last_revision is not None and snapshot.revision<self.last_revision)):
            raise ValueError('completion evidence must advance causally')
        if type(arrived) is not bool or type(fresh) is not bool:raise ValueError('explicit completion evidence flags required')
        counts=self._counts(snapshot)
        fresh=fresh and snapshot.revision>self.last_revision and abs(snapshot.time_s-now)<1e-6
        task_state=snapshot.state[self.mask]
        classification_changed=bool(np.any(task_state!=self.last_task_state))
        fully_classified=counts['observed_classified_cells']==counts['task_cells']
        ready=arrived and fresh and fully_classified
        if self.config['version']==VERSION:ready=ready and not classification_changed
        if not ready:self.since=None
        elif self.since is None:self.since=now
        stable=0. if self.since is None else now-self.since
        complete=ready and stable+1e-7>=self.config['stable_seconds']
        reason=('COMPLETE' if complete else 'NOT_ARRIVED' if not arrived else
                'STALE_SENSOR' if not fresh else 'UNRESOLVED_VOLUME' if not fully_classified else
                'CLASSIFICATION_CHANGED' if self.config['version']==VERSION and classification_changed else 'VERIFYING')
        self.last_time=now;self.last_revision=snapshot.revision
        self.status=dict(counts,arrived=arrived,stable_seconds=stable,complete=complete,reason=reason)
        if self.config['version']==VERSION:self.status['classification_changed']=classification_changed
        self.last_task_state=task_state.copy()
        return dict(self.status)


class TaskCompletionActorCritic(CandidateActorCritic):
    def __init__(self,width=64,layers=2):
        super().__init__(width,layers,candidate_dim=CANDIDATE_DIM,ego_dim=EGO_DIM,map_channels=6,task_channels=4)
        self.policy_schema=SCHEMA


class TaskCompletionEnv(TaskNavigationEnv):
    def __init__(self,probe,task,mapper,capture,limits,**kwargs):
        self.completion_config=validate_config(task['task_completion'])
        kwargs['report']['task_completion_checks']=[]
        super().__init__(probe,task,mapper,capture,limits,**kwargs)

    def reset(self,initial=False):
        super().reset(initial)
        passed=(self.completion.episode_id==self.mapper.episode_id and self.completion.since is None and
            self.completion.last_time is None and not self.completion.status['complete'])
        self.report['reset_audits'][-1]['checks']['completion_monitor_fresh']=passed
        self.report['reset_audits'][-1]['passed']&=passed
        if not passed:raise RuntimeError('task completion reset isolation failed')

    def set_assignment(self,assignment,name='external'):
        super().set_assignment(assignment,name)
        self.completion=TaskCompletionMonitor(self.mapper.snapshot(),self.grid.mask(assignment),self.completion_config)

    def _view_retry_context(self):
        context=super()._view_retry_context()
        context['task_completion_fraction']=self.completion.status['observed_classified_fraction']
        return context

    def _encode_observation(self,snapshot,batch,features,elapsed,allow_new):
        base=super()._encode_observation(snapshot,batch,features,elapsed,allow_new)
        status=self.completion.status
        extra=[status['observed_classified_fraction'],min(status['stable_seconds']/self.completion_config['stable_seconds'],1.)]
        tensors=dict(base.tensors,ego=np.r_[base.tensors['ego'],extra].astype(np.float32))
        tensors['ego'].setflags(write=False)
        return CandidateObservation(base.batch,base.time_s,MappingProxyType(tensors))

    def _fuse_control_frame(self,row):
        fusion=super()._fuse_control_frame(row)
        snapshot=self.mapper.snapshot()
        fresh=bool(fusion.accepted and fusion.valid_rays>0)
        # Called on EVERY sensor frame (5 Hz), including uninformative frames.
        # A newly settled arrival is recognized on the next frame, conservatively.
        status=self.completion.update(snapshot,self.now,arrived=self.navigation_arrived,fresh=fresh)
        self.report['task_completion_checks'].append(dict(status,episode_id=snapshot.episode_id,time_s=self.now,
            map_revision=snapshot.revision,assignment_version=self.assignment.version))
        return fusion

    def _episode_success(self):
        # Termination remains at the 1 Hz decision boundary; safety always wins.
        return (self.failure is None and self.completion.status['complete'] and
                self.completion.last_time is not None and abs(self.completion.last_time-self.now)<1e-6)

    def _transition_reward(self,novelty,elapsed,path,**flags):
        reward,parts=super()._transition_reward(novelty,elapsed,path,**flags)
        parts['task_completion']=self.completion_config['success_bonus']*int(flags.get('successful',False))
        return sum(parts.values()),parts

    def step_stream(self,action,batch_id):
        result=yield from super().step_stream(action,batch_id)
        result[-1]['task_completion']=dict(self.completion.status)
        return result
