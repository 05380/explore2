"""Single-drone fixed-clock candidate environment over real Isaac sensor fusion.

The caller owns SimulationApp and the shared physics clock. This first adapter
advances one drone; creating multiple such adapters is NOT a swarm scheduler.
Policy-selected goals are never replaced with a ranked heuristic fallback.
"""
from dataclasses import asdict
import math,time
import numpy as np
from .exploration_planning import generate_candidates,build_planning_workspace,astar,ObservationPose
from .active_observation import augment_clearance_views,first_unknown_cells_many,VirtualViewCache
from .exploration_mission import yaw_error
from .native_trajectory import ObservedMapGeometry,plan_bspline,plan_braking_trajectory,certify_trajectory,within_flight_bounds,tracking_reference_bounds
from .candidate_policy import encode_observation,transition_reward
from .observation_attempt import ObservationAttempt


def actual_dynamics_violation(substeps,limits):
    """Check every recorded physics step, not only the final 20 Hz state."""
    for sub in substeps:
        v=np.asarray(sub['velocity_mps'])
        measured=dict(speed=float(np.linalg.norm(v)),ascent=max(0.,float(v[2])),descent=max(0.,float(-v[2])),
            acceleration=float(sub['acceleration_mps2']),yaw_rate=abs(float(sub['yaw_rate_rps'])))
        for key,value in measured.items():
            if not math.isfinite(value) or value>getattr(limits,key):
                return dict(time_s=sub['time_s'],quantity=key,measured=value,limit=getattr(limits,key))
    return None


class CandidateEnv:
    def __init__(self,probe,task,mapper,capture,limits,*,camera,bounds,report,drone_id='drone_0',phase='train'):
        self.probe,self.task,self.mapper,self.capture,self.limits=probe,task,mapper,capture,limits
        self.camera,self.physical_bounds,self.report,self.drone_id=camera,bounds,report,drone_id
        self.pc=task['planning'];self.ppo=task['candidate_ppo'];self.execution=task['execution']
        self.margin=self.pc['tracking_margin_m'];self.clearance=limits.obstacle_center_distance+self.margin
        self.bounds=tracking_reference_bounds(self.physical_bounds,self.margin)
        report['flight_bound_protocol']='tracking_tube_v2'
        report['reference_flight_bounds']=dict(lower_m=self.bounds[0].tolist(),upper_m=self.bounds[1].tolist(),
            tracking_margin_m=self.margin,physical_lower_m=list(bounds[0]),physical_upper_m=list(bounds[1]))
        self.clearance_mode=self.pc.get('clearance_mode','cube')
        self.continuous_start_recovery=self.pc.get('continuous_start_recovery',False)
        if type(self.continuous_start_recovery) is not bool:raise ValueError('continuous_start_recovery must be boolean')
        for key in ('retain_certified_hold_on_plan_rejection','enforce_actual_dynamics'):
            if type(self.pc.get(key,False if key.startswith('retain_') else True)) is not bool:raise ValueError(key+' must be boolean')
        fraction=self.pc.get('braking_acceleration_fraction',self.pc['reference_acceleration_fraction'])
        if not math.isfinite(fraction) or not 0<fraction<=1:raise ValueError('invalid braking acceleration fraction')
        stop_window=self.pc.get('certified_wait_stop_max_s',0.)
        if isinstance(stop_window,bool) or not math.isfinite(stop_window) or not 0<=stop_window<=2.:
            raise ValueError('certified WAIT stop window must be within 0..2 seconds')
        self.routing_kwargs=dict(start_clearance_m=self.clearance if self.continuous_start_recovery else None,bounds=self.bounds)
        self.controls_per_decision=round(probe.control_hz/self.pc['decision_hz'])
        self.controls_per_frame=round(probe.control_hz/task['sensor']['fusion_hz'])
        if (self.pc['decision_hz']!=1. or self.controls_per_decision<1 or self.controls_per_frame<1 or
            not math.isclose(self.controls_per_decision*self.pc['decision_hz'],probe.control_hz) or
            not math.isclose(self.controls_per_frame*task['sensor']['fusion_hz'],probe.control_hz)):
            raise ValueError('candidate PPO v1 requires 1 Hz and integer sensor/control ratios')
        self.observation_attempt=ObservationAttempt(self.execution.get('max_uninformative_observation_s',1.0))
        self.episode_number=-1;self.phase=phase
        for key in ('goals','decisions','planner_failures','episodes','transitions'):
            report[key]=[]
        report.setdefault('reset_audits',[])
        self.reset(initial=True)

    @property
    def now(self):return self.probe.timing.physics_time_s

    def reset(self,initial=False):
        previous_episode=getattr(self.mapper,'episode_id',None)
        self.episode_number+=1
        self.observation_attempt.reset()
        cleared_before_capture=True
        if not initial:
            self.probe.reset();settled=self.probe.synchronize_pose_to_renderer(1)
            if not settled['finite'] or settled['collision'] or settled['out_of_bounds']:
                raise RuntimeError('unsafe reset synchronization')
            self.mapper.reset(f'candidate_{self.drone_id}_{self.episode_number}')
            cleared_before_capture=(not self.mapper.sensor_seen.any() and
                not self.mapper.trusted_launch.any() and not self.mapper.log_odds.any() and
                not self.mapper._watermarks and self.mapper.revision==0 and self.mapper.time_s==0.)
            mc=self.task['map'];self.mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m'])
            self.capture(warmup=self.camera['warmup_render_frames'])
        self.state=self.probe.telemetry();self.active=None;self.trajectory=None;self.mode='IDLE'
        self.goal_index=None;self.goal_started=self.now;self.certified_revision=self.mapper.revision
        self.history=[];self.pending=None;self.high_steps=0;self.control_steps=0;self.done=False
        self.planning_workspace=None;self._view_cache=None;self._prepared_map_features=None;self._prepared_map_wall_s=0.
        self.last_novelty=0;self.safety_overrides=0;self.failure=None
        self.report['episodes'].append(dict(episode_id=self.mapper.episode_id,phase=self.phase,start_time_s=self.now,
            initial_position_m=self.state['position_m'],first_frame_index=len(self.report['frames'])-1,
            initial_sensor_novelty_excluded=self.report['frames'][-1]['fusion']['new_sensor_voxels']))
        checks=dict(map_cleared_before_new_capture=bool(cleared_before_capture),
            episode_identity_advanced=bool(initial or self.mapper.episode_id!=previous_episode),
            map_arrays_match_shape=bool(self.mapper.log_odds.shape==self.mapper.spec.shape and
                self.mapper.sensor_seen.shape==self.mapper.spec.shape and self.mapper.trusted_launch.shape==self.mapper.spec.shape),
            no_goal_or_trajectory=bool(self.active is None and self.trajectory is None and self.goal_index is None),
            no_pending_or_planning_cache=bool(self.pending is None and self.planning_workspace is None and
                self._view_cache is None and self._prepared_map_features is None),
            counters_and_history_zero=bool(not self.history and self.high_steps==0 and self.control_steps==0 and
                self.last_novelty==0 and self.safety_overrides==0 and self.failure is None and not self.done))
        self.report['reset_audits'].append(dict(episode_id=self.mapper.episode_id,initial=initial,
            time_s=self.now,checks=checks,passed=all(checks.values())))
        if not all(checks.values()):raise RuntimeError('candidate episode reset isolation failed')
        return None

    def observe(self):
        if self.pending is not None:return self.pending
        started=time.perf_counter();batch_wall=getattr(self,'_prepared_map_wall_s',0.);self._prepared_map_wall_s=0.
        snapshot=self.mapper.snapshot()
        prepared=getattr(self,'_prepared_map_features',None)
        if prepared is not None:
            if (prepared['episode_id']!=snapshot.episode_id or
                    prepared['map_revision']!=snapshot.revision):
                raise ValueError('stale prepared map features')
            prepared_safe=prepared['safe'];prepared_frontier=prepared['frontier']
            self._prepared_map_features=None
        else:
            prepared_safe=prepared_frontier=None
        self.planning_workspace=build_planning_workspace(snapshot,self.state['position_m'],self.clearance,self.bounds,
            self.clearance_mode,self.continuous_start_recovery,safe=prepared_safe)
        self.safe=self.planning_workspace.safe
        shared=getattr(self.probe,'shared',None)
        self._view_cache=VirtualViewCache(snapshot,getattr(shared,'device',None))
        cfg=self.task['mission'].get('active_observation',{})
        if cfg.get('selection') in ('stationary_scan_v1','stationary_scan_v2'):
            from .scan_curriculum import stationary_scan_candidates
            batch,features=stationary_scan_candidates(snapshot,self.state['position_m'],
                self.report['episodes'][-1]['initial_position_m'],self.camera,self.safe,self.clearance,
                drone_id=self.drone_id,batch_sequence=self.high_steps,bounds=self.bounds,
                continue_valid=self.active is not None and self.mode=='EXECUTING',slots=self.pc['slots'],
                headings=cfg['headings'],direct_anchor=cfg['selection']=='stationary_scan_v2',clearance_mode=self.clearance_mode,
                continuous_start_recovery=self.continuous_start_recovery)
        elif cfg.get('selection')=='local_move_scan_v1':
            from .scan_curriculum import local_move_candidates
            batch,features=local_move_candidates(snapshot,self.state['position_m'],self.camera,self.safe,self.clearance,
                drone_id=self.drone_id,batch_sequence=self.high_steps,bounds=self.bounds,
                continue_valid=self.active is not None and self.mode=='EXECUTING',slots=self.pc['slots'],
                headings=cfg['headings'],radius_m=cfg['radius_m'],min_move_m=cfg['min_move_m'],max_positions=cfg['max_positions'],
                clearance_mode=self.clearance_mode,continuous_start_recovery=self.continuous_start_recovery)
        else:
            batch=generate_candidates(snapshot,self.state['position_m'],drone_id=self.drone_id,batch_sequence=self.high_steps,
                slots=self.pc['slots'],clearance_m=self.clearance,bounds=self.bounds,local_route_m=self.pc['local_route_m'],
                standoff_m=self.pc['frontier_standoff_m'],camera=self.camera,clearance_mode=self.clearance_mode,
                continuous_start_recovery=self.continuous_start_recovery,continue_valid=self.active is not None and self.mode=='EXECUTING',
                workspace=self.planning_workspace,frontier_mask=prepared_frontier)
            # Supply feasible gap observations continuously; the actor chooses whether
            # they are useful. No stagnation trigger, cooldown ranking or top-k fallback.
            batch,features,_=augment_clearance_views(snapshot,batch,self.state['position_m'],self.camera,self.safe,
                self.clearance,[],self.now,cooldown_s=0.,max_views=cfg.get('max_views',16),max_positions=cfg.get('max_positions',12),
                local_route_m=self.pc['local_route_m'],bounds=self.bounds,subvoxel_offset_fraction=cfg.get('subvoxel_offset_fraction',.48),
                clearance_mode=self.clearance_mode,selection=cfg.get('selection','weighted_coverage_v1'),
                continuous_start_recovery=self.continuous_start_recovery,
                reachable=(self.planning_workspace.parents,self.planning_workspace.distances),view_cache=self._view_cache)
        batch,features=self._augment_candidates(snapshot,batch,features)
        missing=[pose for pose in batch.slots if pose is not None and
            'estimated_unknown_hits' not in features.setdefault(pose.candidate_id,{})]
        for pose,hits in zip(missing,first_unknown_cells_many(
                snapshot,missing,self.camera,stride=64,cache=self._view_cache)):
            features[pose.candidate_id]['estimated_unknown_hits']=len(hits)
        elapsed=self.now-self.goal_started if self.active else 0.
        allow_new=self.active is None or elapsed>=self.ppo['min_goal_commit_s']
        self.pending=self._encode_observation(snapshot,batch,features,elapsed,allow_new)
        self.last_observation_wall_s=batch_wall+time.perf_counter()-started
        return self.pending

    def _augment_candidates(self,snapshot,batch,features):
        return batch,features

    def _encode_observation(self,snapshot,batch,features,elapsed,allow_new):
        return encode_observation(snapshot,batch,self.state,**self._encoder_arguments(features,elapsed,allow_new))

    def _encoder_arguments(self,features,elapsed,allow_new):
        return dict(now=self.now,limits=self.limits,features=features,
            history=self.history,active=self.active,remaining_trajectory_s=self.trajectory.end_time-self.now if self.trajectory else 0.,
            goal_elapsed_s=elapsed,episode_remaining=max(0.,1-self.high_steps/self.ppo['episode_steps']),
            last_measured_novelty=self.last_novelty,braking=self.mode=='BRAKING',allow_new_goal=allow_new)

    def _fuse_control_frame(self,row):
        fusion=self.capture();row['fusion']=asdict(fusion)
        return fusion

    def _transition_reward(self,novelty,elapsed,path,**flags):
        return transition_reward(novelty,elapsed,path,**flags)

    def _on_new_goal(self):pass

    def _on_pose_reached(self):
        """Hook after physical arrival and current-map revalidation."""

    def _finish_active(self,reason):
        self.observation_attempt.reset()
        if self.active is not None:
            self.history.append(dict(position_m=self.active.position_m,yaw_rad=self.active.yaw_rad,time_s=self.now))
            self.report['goals'][self.goal_index].update(end_time_s=self.now,status=reason,completed=reason=='OBSERVED')
        self.active=None;self.goal_index=None

    def _retain_certified_hold(self,reason):
        # A rejected new route must not discard an already safe, settled hold.
        # No substitute target is selected, and current map clearance is rechecked.
        t=self.trajectory
        if self.mode!='HOLDING' or self.active is not None or t is None or self.now<t.end_time:return False
        snap=self.mapper.snapshot()
        if t.episode_id!=snap.episode_id or t.frame_id!=snap.spec.frame_id or t.map_revision>snap.revision:return False
        ref=t.sample(self.now)
        if max(np.linalg.norm(ref.velocity),np.linalg.norm(ref.acceleration),abs(ref.yaw_rate))>1e-6:return False
        distance=ObservedMapGeometry(snap).clearance(ref.position,self.clearance+.01)
        error=math.dist(self.state['position_m'],ref.position)
        if distance<self.clearance or error>self.margin or not within_flight_bounds(ref.position,self.bounds):return False
        self.certified_revision=snap.revision
        self.report['events'].append(dict(event='CERTIFIED_HOLD_RETAINED',reason=reason,time_s=self.now,
            episode_id=snap.episode_id,trajectory_id=t.trajectory_id,checked_map_revision=snap.revision,
            center_clearance_m=distance,required_center_clearance_m=self.clearance,tracking_error_m=error))
        return True

    def _certified_wait_stop(self):
        """Recheck a bounded existing stop when a new straight brake is unsafe.

        This never chooses a new goal. The same reference is retained, the
        current goal is canceled, and map/dynamic checks continue while stopping.
        Zero disables this optional single-drone execution safeguard.
        """
        maximum=self.pc.get('certified_wait_stop_max_s',0.)
        t=self.trajectory
        if maximum<=0 or self.mode!='EXECUTING' or self.active is None or t is None:return None
        remaining=max(0.,t.end_time-self.now)
        if remaining>maximum:return None
        # Reaching the endpoint does not discard its certified stationary hold.
        # Only an already slow vehicle may retain this reference after its end;
        # the normal per-physics-step tracking/dynamics checks remain active.
        endpoint_hold=self.now>=t.end_time
        if endpoint_hold:
            speed=float(np.linalg.norm(self.state['linear_velocity_mps']))
            if not math.isfinite(speed) or speed>.1:return None
        snapshot=self.mapper.snapshot()
        if (t.episode_id!=snapshot.episode_id or t.frame_id!=snapshot.spec.frame_id or
            t.map_revision>snapshot.revision):return None
        endpoint=t.sample(t.end_time)
        if max(np.linalg.norm(endpoint.velocity),np.linalg.norm(endpoint.acceleration),abs(endpoint.yaw_rate))>1e-6:return None
        error=math.dist(self.state['position_m'],t.sample(self.now).position)
        if not math.isfinite(error) or error>self.margin:return None
        certificate=certify_trajectory(t,ObservedMapGeometry(snapshot),self.limits,
            tracking_margin=self.margin,from_time_s=min(self.now,t.end_time),flight_bounds=self.bounds)
        if not certificate['passed']:return None
        return dict(certificate,remaining_reference_s=remaining,endpoint_hold=endpoint_hold,tracking_error_at_request_m=error,
            max_remaining_reference_s=maximum,scope='bounded existing stop, goal canceled; not a new target')

    def _brake(self,reason):
        if (reason=='PLAN_REJECTED' and self.pc.get('retain_certified_hold_on_plan_rejection',False)
                and self._retain_certified_hold(reason)):return True
        if self.mode in ('BRAKING','HOLDING') and self.trajectory is not None and reason=='WAIT':return True
        yaw_rate=self.state.get('substeps',[dict(yaw_rate_rps=0.)])[-1]['yaw_rate_rps']
        trajectory,certificate=plan_braking_trajectory(self.mapper.snapshot(),self.state['position_m'],
            self.state['linear_velocity_mps'],self.state['yaw_rad'],yaw_rate,self.now,self.limits,
            tracking_margin=self.margin,trajectory_id=f'ppo_brake_{len(self.report["plans"])}',drone_id=self.drone_id,
            acceleration_fraction=self.pc.get('braking_acceleration_fraction',self.pc['reference_acceleration_fraction']),flight_bounds=self.bounds)
        self.report['plans'].append(dict(kind='BRAKE',reason=reason,certificate=certificate,
            trajectory=trajectory.to_dict() if trajectory else None,episode_id=self.mapper.episode_id))
        retained=self._certified_wait_stop() if trajectory is None and reason=='WAIT' else None
        self._finish_active(reason)
        if retained is not None:
            self.mode='BRAKING';self.certified_revision=self.mapper.revision;self.safety_overrides+=1
            self.report['plans'].append(dict(kind='WAIT_RETAINED_STOP',reason=reason,certificate=retained,
                trajectory=self.trajectory.to_dict(),episode_id=self.mapper.episode_id))
            self.report['events'].append(dict(event='CERTIFIED_WAIT_STOP_RETAINED',reason=reason,
                time_s=self.now,episode_id=self.mapper.episode_id,trajectory_id=self.trajectory.trajectory_id,
                checked_map_revision=self.mapper.revision,remaining_reference_s=retained['remaining_reference_s']))
            return True
        if trajectory is None:
            self.report['plans'][-1]['rejected_at_time_s']=self.now
            self.failure='NO_SAFE_BRAKE';return False
        self.trajectory,self.mode=trajectory,'BRAKING';self.certified_revision=self.mapper.revision
        return True

    def _revalidate(self):
        if self.trajectory is None or self.certified_revision==self.mapper.revision:return True
        geometry=ObservedMapGeometry(self.mapper.snapshot())
        cert=(certify_trajectory(self.trajectory,geometry,self.limits,tracking_margin=self.margin,from_time_s=self.now,flight_bounds=self.bounds)
              if self.now<self.trajectory.end_time else
              dict(passed=geometry.clearance(self.trajectory.sample(self.now).position,self.clearance+.01)>=self.clearance and
                   within_flight_bounds(self.trajectory.sample(self.now).position,self.bounds),
                   reason='HOLD_CLEARANCE'))
        self.certified_revision=self.mapper.revision
        if cert['passed']:return True
        self.safety_overrides+=1
        self.report['events'].append(dict(event='REFERENCE_INVALIDATED',time_s=self.now,certificate=cert,
            episode_id=self.mapper.episode_id,trajectory_id=self.trajectory.trajectory_id))
        return self._brake('MAP_INVALIDATED')

    def step(self,action,batch_id):
        stream=self.step_stream(action,batch_id)
        try:trajectory=next(stream)
        except StopIteration as done:return done.value
        while True:
            state=self.probe.step_trajectory(trajectory,self.limits)
            try:trajectory=stream.send(state)
            except StopIteration as done:return done.value

    def _episode_success(self):return False

    def step_stream(self,action,batch_id):
        """Prepare and consume controls; the caller alone owns the physics clock."""
        if self.done:raise ValueError('reset required after terminal or truncated transition')
        observation=self.observe()
        if observation.batch.episode_id!=self.mapper.episode_id or observation.batch.map_revision!=self.mapper.revision:
            raise ValueError('map changed after frozen observation')
        selected=observation.resolve(action,batch_id)
        self.pending=None;begin=self.now;overrides_before=self.safety_overrides
        switched=False;planner_failed=False;novelty=0;path=0.;completed=0;peer_barrier=False
        decision=dict(episode_id=self.mapper.episode_id,phase=self.phase,time_s=begin,batch=asdict(observation.batch),
            selected_index=int(action),action_mask=observation.tensors['action_mask'].tolist(),
            requested='POSE' if isinstance(selected,ObservationPose) else selected,
            observation_wall_s=self.last_observation_wall_s,heuristic_fallback=False)
        self.report['decisions'].append(decision)
        if selected=='WAIT':
            self._brake('WAIT')
        elif selected=='CONTINUE':
            if self.active is None or self.mode!='EXECUTING':raise ValueError('CONTINUE without active certified target')
        else:
            same=self.active is not None and math.dist(selected.position_m,self.active.position_m)<.1 and yaw_error(selected.yaw_rad,self.active.yaw_rad)<.1
            if not same:
                snapshot=self.mapper.snapshot()
                if self.task['mission'].get('active_observation',{}).get('selection')=='stationary_scan_v2':
                    from .scan_curriculum import stationary_scan_route
                    route=stationary_scan_route(snapshot,self.state['position_m'],selected.position_m,self.clearance,self.bounds)
                elif self.task['mission'].get('active_observation',{}).get('selection')=='local_move_scan_v1':
                    from .scan_curriculum import local_move_route
                    route=local_move_route(snapshot,self.state['position_m'],selected.position_m,self.clearance,self.bounds,
                        safe=self.safe,continuous_start_recovery=self.continuous_start_recovery)
                else:
                    route=astar(snapshot,self.state['position_m'],selected.position_m,self.clearance,self.bounds,safe=self.safe,
                        continuous_start_recovery=self.continuous_start_recovery)
                trajectory,certificate=plan_bspline(snapshot,route,self.limits,start_yaw=self.state['yaw_rad'],goal_yaw=selected.yaw_rad,
                    start_time=self.now,velocity=self.state['linear_velocity_mps'],tracking_margin=self.margin,
                    trajectory_id=f'ppo_goal_{len(self.report["goals"])}',drone_id=self.drone_id,
                    acceleration_fraction=self.pc['reference_acceleration_fraction'],flight_bounds=self.bounds)
                self.report['plans'].append(dict(kind='GOAL',candidate_id=selected.candidate_id,route=asdict(route),
                    certificate=certificate,trajectory=trajectory.to_dict() if trajectory else None,episode_id=self.mapper.episode_id))
                if trajectory is None:
                    planner_failed=True
                    self.report['planner_failures'].append(dict(time_s=self.now,candidate_id=selected.candidate_id,reason=certificate['reason']))
                    self._brake('PLAN_REJECTED')
                else:
                    switched=self.active is not None
                    self._finish_active('SWITCHED')
                    self.active,self.trajectory,self.mode=selected,trajectory,'EXECUTING'
                    self._on_new_goal()
                    self.goal_started=self.now;self.certified_revision=self.mapper.revision
                    self.goal_index=len(self.report['goals'])
                    self.report['goals'].append(dict(episode_id=self.mapper.episode_id,phase=self.phase,pose=asdict(selected),
                        batch_id=batch_id,start_time_s=self.now,completed=False,status='EXECUTING',trajectory_id=trajectory.trajectory_id))
        for _ in range(self.controls_per_decision):
            if self.failure or not self._revalidate():break
            previous=np.array(self.state['position_m'])
            from .vector_episode import PeerEpisodeBarrier
            try:self.state=yield self.trajectory
            except PeerEpisodeBarrier:
                peer_barrier=True;break
            self.control_steps+=1
            for sub in self.state['substeps']:
                current=np.array(sub['position_m']);path+=float(np.linalg.norm(current-previous));previous=current
            row=dict(self.state,episode_id=self.mapper.episode_id,phase=self.phase,time_s=self.now,mode=self.mode,
                trajectory_id=self.trajectory.trajectory_id,map_revision=self.mapper.revision,high_step=self.high_steps)
            self.report['trace'].append(row)
            if not self.state['finite'] or self.state['collision'] or self.state['out_of_bounds']:
                self.failure='PHYSICAL_SAFETY_EVENT';break
            violation=actual_dynamics_violation(self.state['substeps'],self.limits) if self.pc.get('enforce_actual_dynamics',True) else None
            if violation is not None:
                self.failure='ACTUAL_DYNAMIC_LIMIT_EXCEEDED'
                self.report['events'].append(dict(event=self.failure,episode_id=self.mapper.episode_id,**violation));break
            if max(s['tracking_error_m'] for s in self.state['substeps'])>self.margin:
                self.failure='TRACKING_MARGIN_EXCEEDED';break
            if self.control_steps%self.controls_per_frame==0:
                fusion=self._fuse_control_frame(row);novelty+=fusion.new_sensor_voxels
                # Map changes can invalidate a just-arrived pose. Certify before
                # crediting completion and before the next policy observation.
                if not self._revalidate():break
                reached=(self.active is not None and self.mode=='EXECUTING' and self.now>=self.trajectory.end_time
                    and math.dist(self.state['position_m'],self.active.position_m)<=self.execution['goal_position_tolerance_m']
                    and yaw_error(self.state['yaw_rad'],self.active.yaw_rad)<=self.execution['goal_yaw_tolerance_rad']
                    and self.state['speed_mps']<=self.execution['max_arrival_speed_mps'] and self.state['up_z']>=math.cos(.2))
                if reached:self._on_pose_reached()
                outcome=self.observation_attempt.update(reached,fusion,self.now)
                if outcome is not None:
                    row['observation_attempt_outcome']=outcome
                    self.report['goals'][self.goal_index]['observation_attempt_finished']=True
                    self.report['events'].append(dict(event='OBSERVATION_ATTEMPT_FINISHED',outcome=outcome,
                        time_s=self.now,goal_index=self.goal_index,episode_id=self.mapper.episode_id))
                    self._finish_active(outcome);self.mode='HOLDING';completed+=int(outcome=='OBSERVED')
            if self.mode=='BRAKING' and self.now>=self.trajectory.end_time and self.state['speed_mps']<=.1:
                self.mode='HOLDING'
                self.report['events'].append(dict(event='SAFE_STOP',time_s=self.now,speed_mps=self.state['speed_mps'],episode_id=self.mapper.episode_id))
            if self.active is not None and self.now-self.goal_started>self.task['mission']['goal_timeout_s']:
                self.safety_overrides+=1
                if not self._brake('GOAL_TIMEOUT'):break
        self.high_steps+=1;self.last_novelty=novelty
        successful=bool(self._episode_success()) and self.failure is None
        terminated=self.failure is not None or successful
        truncated=not terminated and (peer_barrier or self.high_steps>=self.ppo['episode_steps'])
        self.done=terminated or truncated
        reward,components=self._transition_reward(novelty,self.now-begin,path,switched=switched,planner_failed=planner_failed,
            safety_override=self.safety_overrides>overrides_before,terminated=terminated,successful=successful)
        info=dict(episode_id=self.mapper.episode_id,phase=self.phase,start_time_s=begin,end_time_s=self.now,elapsed_s=self.now-begin,
            action=int(action),batch_id=batch_id,requested=decision['requested'],reward=reward,reward_components=components,
            new_sensor_voxels=novelty,path_length_m=path,completed_goals=completed,switched=switched,planner_failed=planner_failed,
            safety_overrides=self.safety_overrides-overrides_before,terminated=terminated,truncated=truncated,failure=self.failure,successful=successful)
        self.report['transitions'].append(info)
        if peer_barrier and not terminated:info['truncation_reason']='PEER_CONTROL_BARRIER'
        if self.done:self.report['episodes'][-1].update(end_time_s=self.now,terminated=terminated,truncated=truncated,successful=successful)
        if peer_barrier and not terminated:self.report['episodes'][-1]['truncation_reason']='PEER_CONTROL_BARRIER'
        defer=getattr(self.probe,'defer_observation',False)
        return (None if terminated or defer else self.observe()),reward,terminated,truncated,info
