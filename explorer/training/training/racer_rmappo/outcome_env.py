"""Execution feedback and optional versioned measured-progress reward.

No action substitution, safety-mask relaxation or scene truth. Without an
explicit exploration_reward config the previous reward is unchanged.
The feedback ablation zeros only the added inputs.
"""
import math
import numpy as np
from .region_env import RegionCandidateEnv
from .execution_feedback import ExecutionRecord,ReachabilityLedger
from .view_retry import ViewRetryCooldown
from .task_potential import TaskPotential
from .outcome_policy import append_execution_feedback
from .active_observation import missing_clearance_support,first_unknown_cells
from .exploration_planning import clearance_mask
from .exploration_mission import yaw_error
from .exploration_reward import MeasuredProgressReward,ARRIVAL_VERSION,ArrivalLedger


class OutcomeCandidateEnv(RegionCandidateEnv):
    def __init__(self,probe,task,mapper,capture,limits,**kwargs):
        self.progress_reward=MeasuredProgressReward.from_config(task.get('exploration_reward'))
        self.view_retry=ViewRetryCooldown.from_config(task.get('view_retry'))
        self.task_potential=TaskPotential.from_config(task.get('task_potential'),task['candidate_ppo']['gamma'])
        if self.task_potential is not None:
            if self.progress_reward is None:
                raise ValueError('task potential requires explicit measured progress reward')
            if task['region_tasks'].get('diagnostic_eval_transfer'):
                raise ValueError('task potential v1 requires a fixed assignment per episode')
        self.feedback_enabled=task['execution_feedback']['enabled']
        if type(self.feedback_enabled) is not bool:raise ValueError('feedback enabled must be boolean')
        camera=kwargs['camera'];stride=task['sensor']['pixel_stride']
        self.rays_per_frame=len(range(0,camera['height'],stride))*len(range(0,camera['width'],stride))
        for key in ('execution_feedback','feedback_observations'):kwargs['report'][key]=[]
        super().__init__(probe,task,mapper,capture,limits,**kwargs)

    def reset(self,initial=False):
        super().reset(initial)
        snapshot=self.mapper.snapshot()
        safe=clearance_mask(snapshot,self.clearance,self.bounds,mode=self.clearance_mode)
        self.reachability=ReachabilityLedger(snapshot,safe,self.state['position_m'],**self.routing_kwargs)
        self.outcomes=[];self.active_feedback=None
        self.arrival_ledger=(ArrivalLedger(snapshot.spec.index(self.state['position_m']),self.progress_reward.max_arrivals_per_episode)
            if self.progress_reward is not None and self.progress_reward.version==ARRIVAL_VERSION else None)
        self.report['episodes'][-1]['initial_feedback_connected_indices']=sorted(self.reachability.current)
        checks=dict(outcomes_empty=not self.outcomes and self.active_feedback is None,
            reachability_identity=self.reachability.episode_id==snapshot.episode_id,
            arrival_ledger_fresh=self.arrival_ledger is None or
                (self.arrival_ledger.count==0 and not self.arrival_ledger.goals and
                 self.arrival_ledger.visited=={self.arrival_ledger.initial_cell}))
        self.report['reset_audits'][-1]['checks'].update(checks)
        self.report['reset_audits'][-1]['passed']&=all(checks.values())
        if not all(checks.values()):raise RuntimeError('outcome reset isolation failed')

    def set_assignment(self,assignment,name='external'):
        if getattr(self,'task_potential',None) is not None and getattr(self,'assignment',None) is not None:
            raise ValueError('task potential v1 requires a fixed assignment per episode')
        return super().set_assignment(assignment,name)

    def _refresh_progress(self,snapshot,safe=None):
        if safe is None:safe=clearance_mask(snapshot,self.clearance,self.bounds,mode=self.clearance_mode)
        self.reachability.update(snapshot,safe,self.state['position_m'])

    def _view_retry_context(self):
        return dict(arrived_at_task=False,task_completion_fraction=0.)

    def _encode_observation(self,snapshot,batch,features,elapsed,allow_new):
        base=super()._encode_observation(snapshot,batch,features,elapsed,allow_new)
        self._refresh_progress(snapshot,self.safe)
        active=self.active_feedback.summary(snapshot,self.reachability,self.now) if self.active_feedback is not None else None
        graph=self.reachability.summary()
        result=append_execution_feedback(base,self.outcomes,active,graph,enabled=self.feedback_enabled)
        retry_audit=None
        if self.view_retry is not None:
            result,retry_audit=self.view_retry.apply(result,self.outcomes,**self._view_retry_context())
            region_log=self.report['region_observations'][-1]
            region_log['valid_pose_actions_before_retry']=region_log['valid_pose_actions']
            region_log['valid_pose_actions']=int(result.tensors['action_mask'][:-2].sum())
        self.report['feedback_observations'].append(dict(episode_id=snapshot.episode_id,time_s=self.now,
            map_revision=snapshot.revision,batch_id=result.batch.batch_id,enabled=self.feedback_enabled,
            completed_feedback_records=len(self.outcomes),active=active,graph=graph,
            candidate_feedback=result.tensors['candidates'][:,20:].tolist(),ego_feedback=result.tensors['ego'][28:].tolist()))
        if retry_audit is not None:self.report['feedback_observations'][-1]['view_retry']=retry_audit
        return result

    def _on_new_goal(self):
        super()._on_new_goal();snapshot=self.mapper.snapshot()
        self._refresh_progress(snapshot,self.safe)
        weights,_,_,_=missing_clearance_support(snapshot,self.safe,self.state['position_m'],
            self.clearance,self.bounds,self.clearance_mode,self.continuous_start_recovery)
        predicted=first_unknown_cells(snapshot,self.active,self.camera)
        self.active_feedback=ExecutionRecord(snapshot.episode_id,snapshot.revision,tuple(self.active.position_m),
            self.active.yaw_rad,self.now,tuple(sorted(predicted&weights.keys())),self.reachability.total_new,self.rays_per_frame)

    def _fuse_control_frame(self,row):
        fusion=super()._fuse_control_frame(row)
        if self.active is not None and self.active_feedback is not None:
            settled=(self.mode=='EXECUTING' and self.now>=self.trajectory.end_time and
                math.dist(self.state['position_m'],self.active.position_m)<=self.execution['goal_position_tolerance_m'] and
                yaw_error(self.state['yaw_rad'],self.active.yaw_rad)<=self.execution['goal_yaw_tolerance_rad'] and
                self.state['speed_mps']<=self.execution['max_arrival_speed_mps'] and self.state['up_z']>=math.cos(.2))
            self.active_feedback.add_frame(fusion,settled)
        return fusion

    def _on_pose_reached(self):
        super()._on_pose_reached()
        if self.arrival_ledger is None:return
        snapshot=self.mapper.snapshot()
        event=self.arrival_ledger.record(self.goal_index,snapshot.spec.index(self.active.position_m))
        if event is not None:
            event.update(time_s=self.now,map_revision=snapshot.revision,actual_position_m=list(self.state['position_m']))
            self._step_arrival_events.append(event)
            self.report['goals'][self.goal_index]['first_arrival']=dict(event)

    def _finish_active(self,reason):
        if (self.progress_reward is not None and reason=='WAIT' and
                self.active is not None and self.mode=='EXECUTING'):
            self._wait_abandoned_goal_indices.append(self.goal_index)
        if self.active is not None and self.active_feedback is not None:
            snapshot=self.mapper.snapshot();self._refresh_progress(snapshot)
            result=self.active_feedback.summary(snapshot,self.reachability,self.now,reason)
            self.outcomes.append(result);self.report['execution_feedback'].append(result)
        self.active_feedback=None
        super()._finish_active(reason)

    def _transition_reward(self,novelty,elapsed,path,**flags):
        reward,parts=super()._transition_reward(novelty,elapsed,path,**flags)
        if self.progress_reward is None:return reward,parts
        # Refresh before the reward is stored in the rollout, including a
        # terminal/truncated final frame. The map itself is never modified.
        snapshot=self.mapper.snapshot();self._refresh_progress(snapshot)
        delta=self.reachability.total_new-self._reward_connected_before
        self._step_reward_details=dict(version=self.progress_reward.version,map_revision=snapshot.revision,
            initial_connected_cells=self.reachability.initial_count,
            total_new_before=self._reward_connected_before,total_new_after=self.reachability.total_new,
            first_connected_cells=delta,first_connected_volume_m3=delta*snapshot.spec.resolution**3,
            wait_abandoned_goal_indices=list(self._wait_abandoned_goal_indices))
        count=0
        if self.progress_reward.version==ARRIVAL_VERSION:
            count=sum(e['credited'] for e in self._step_arrival_events)
            self._step_reward_details['arrival_events']=list(self._step_arrival_events)
            self._step_reward_details['credited_arrivals']=count
        reward,parts=self.progress_reward.compose(parts,delta,snapshot.spec.resolution,
            switched=flags['switched'],wait_abandonments=len(self._wait_abandoned_goal_indices),new_arrivals=count)
        if getattr(self,'task_potential',None) is not None:
            value,self._step_potential_details=self.task_potential.transition(self._task_distance_before,
                self.grid.distance(self.state['position_m'],self.assignment),elapsed,terminated=bool(flags['terminated']))
            self._step_potential_details['assignment_version']=self.assignment.version
            parts['task_potential']=value
            reward=sum(parts.values())
        return reward,parts

    def step_stream(self,action,batch_id):
        if getattr(self,'task_potential',None) is not None:
            self.observe()
            self._task_distance_before=self.grid.distance(self.state['position_m'],self.assignment)
        before=self.reachability.total_new
        self._reward_connected_before=before;self._wait_abandoned_goal_indices=[];self._step_arrival_events=[]
        result=yield from super().step_stream(action,batch_id)
        if result[2]:self._refresh_progress(self.mapper.snapshot())
        result[-1].update(reachability=self.reachability.summary(),
            first_certified_cells_this_step=self.reachability.total_new-before,
            execution_feedback_enabled=self.feedback_enabled)
        if self.progress_reward is not None:
            result[-1]['measured_progress_reward']=self._step_reward_details
        if getattr(self,'task_potential',None) is not None:
            result[-1]['task_potential_reward']=self._step_potential_details
        return result
