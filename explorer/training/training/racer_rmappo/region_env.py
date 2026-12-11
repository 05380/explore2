"""Single-drone regional exploration adapter, with explicit diagnostic transfers.

No peer agent, region-completion decision, or autonomous assistance is simulated.
A transfer changes task context only; the map, ledger and physics clock persist.
"""
from dataclasses import asdict
import numpy as np
from .candidate_env import CandidateEnv
from .region_tasks import TaskGrid,RegionAssignment,EpisodeInformationLedger
from .region_policy import encode_region_observation,region_reward


class RegionCandidateEnv(CandidateEnv):
    def __init__(self,probe,task,mapper,capture,limits,**kwargs):
        self.region_config=task['region_tasks'];self.grid=TaskGrid(mapper.spec,self.region_config['grid_shape'])
        self.regions={name:self.grid.ids_in_box(value['lower'],value['upper']) for name,value in self.region_config['regions'].items()}
        for key in ('assignments','region_observations'):kwargs['report'][key]=[]
        super().__init__(probe,task,mapper,capture,limits,**kwargs)

    def reset(self,initial=False):
        super().reset(initial)
        self.ledger=EpisodeInformationLedger(self.mapper.snapshot(),self.grid)
        self.assignment=None;self.active_assignment_version=None;self.last_assigned_novelty=0
        self._step_assigned=self._step_total=0
        cycle=self.region_config['training_region_cycle']
        name=cycle[self.episode_number%len(cycle)] if self.phase=='train' else self.region_config['evaluation_region']
        self.set_assignment(RegionAssignment(self.mapper.episode_id,self.drone_id,1,self.regions[name],self.now,'INITIAL_RULE_TASK'),name)
        self.report['episodes'][-1].update(initial_task_region=name,initial_task_ids=list(self.assignment.task_ids),
            ledger_initial_seen_indices=np.argwhere(self.ledger.seen).tolist())
        checks=dict(region_ledger_identity=self.ledger.episode_id==self.mapper.episode_id,
            assignment_identity=self.assignment.episode_id==self.mapper.episode_id,
            regional_counters_zero=self._step_assigned==0 and self._step_total==0 and self.last_assigned_novelty==0)
        self.report['reset_audits'][-1]['checks'].update(checks)
        self.report['reset_audits'][-1]['passed']&=all(checks.values())
        if not all(checks.values()):raise RuntimeError('regional reset isolation failed')

    def set_assignment(self,assignment,name='external'):
        assignment.validate(self.grid,self.mapper.episode_id,self.drone_id)
        if assignment.issued_time_s>self.now+1e-7:raise ValueError('assignment from future clock')
        if self.assignment is not None and (assignment.version<=self.assignment.version or assignment.issued_time_s<self.assignment.issued_time_s):
            raise ValueError('stale assignment version/time')
        previous=self.assignment
        self.assignment=assignment;self.pending=None;self.last_assigned_novelty=0
        self.report['assignments'].append(dict(assignment=asdict(assignment),region_name=name,phase=self.phase,
            previous_version=previous.version if previous else None,map_revision=self.mapper.revision,
            ledger_credited_count=self.ledger.credited,physics_time_s=self.now,
            ledger_seen_count=int(self.ledger.seen.sum()),map_sensor_seen_count=int(self.mapper.snapshot().sensor_seen.sum())))

    def observe(self):
        transfer=self.region_config.get('diagnostic_eval_transfer')
        if (transfer and self.phase=='eval' and not self.done and self.assignment.version==1
            and self.high_steps>=transfer['after_steps']):
            name=transfer['region']
            self.set_assignment(RegionAssignment(self.mapper.episode_id,self.drone_id,self.assignment.version+1,
                self.regions[name],self.now,'DIAGNOSTIC_TRANSFER_NOT_COMPLETION'),name)
        return super().observe()

    def _encode_observation(self,snapshot,batch,features,elapsed,allow_new):
        changed=self.active is not None and self.active_assignment_version!=self.assignment.version
        result=encode_region_observation(snapshot,batch,self.state,grid=self.grid,assignment=self.assignment,camera=self.camera,
            last_assigned_novelty=self.last_assigned_novelty,active_assignment_version=self.active_assignment_version,
            view_cache=self._view_cache,**self._encoder_arguments(features,elapsed,allow_new or changed))
        tokens=result.tensors['candidates'];present=result.tensors['present']
        self.report['region_observations'].append(dict(episode_id=self.mapper.episode_id,phase=self.phase,time_s=self.now,
            batch_id=result.batch.batch_id,assignment_version=self.assignment.version,task_ids=list(self.assignment.task_ids),
            drone_inside_task=self.grid.point_inside(self.state['position_m'],self.assignment),
            outside_task_candidate_count=int(np.sum(present&(tokens[:,14]==0))),
            advancing_candidate_count=int(np.sum(present&(tokens[:,16]>0))),
            regional_gain_candidate_count=int(np.sum(present&(tokens[:,17]>0))),
            valid_pose_actions=int(result.tensors['action_mask'][:-2].sum())))
        return result

    def _on_new_goal(self):self.active_assignment_version=self.assignment.version

    def _fuse_control_frame(self,row):
        fusion=super()._fuse_control_frame(row)
        credit=self.ledger.consume(self.mapper.snapshot(),self.assignment)
        if credit['new_sensor_voxels']!=fusion.new_sensor_voxels:
            raise RuntimeError('sensor fusion and persistent task ledger disagree')
        self._step_total+=credit['new_sensor_voxels'];self._step_assigned+=credit['assigned_new_sensor_voxels']
        row['region_credit']=credit;self.report['frames'][-1]['region_credit']=credit
        return fusion

    def _transition_reward(self,novelty,elapsed,path,**flags):
        if novelty!=self._step_total:raise RuntimeError('regional transition novelty mismatch')
        self.last_assigned_novelty=self._step_assigned
        return region_reward(self._step_assigned,novelty,elapsed,path,**self.region_config['reward'],**flags)

    def step_stream(self,action,batch_id):
        self.observe()  # Apply only a due boundary transfer before freezing context.
        assignment=self.assignment;self._step_total=self._step_assigned=0
        result=yield from super().step_stream(action,batch_id)
        result[-1].update(assignment_version=assignment.version,task_ids=list(assignment.task_ids),
            assigned_new_sensor_voxels=self._step_assigned,outside_task_new_sensor_voxels=self._step_total-self._step_assigned)
        return result
