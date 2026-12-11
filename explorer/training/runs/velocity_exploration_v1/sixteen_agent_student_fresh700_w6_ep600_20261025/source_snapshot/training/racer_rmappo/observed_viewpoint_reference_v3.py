"""Bounded transfer jobs and opportunistic observation, without motion commands."""
import torch

from .observed_viewpoint_reference import ObservedViewpointReferenceV2

MODE_V3='observed_viewpoint_pose_v3'


class ObservedViewpointReferenceV3(ObservedViewpointReferenceV2):
    route_details_enabled=True

    def __init__(self,*args,**kwargs):
        self.cleanup=kwargs.pop('cleanup',None)
        super().__init__(*args,**kwargs)
        shape=(self.worlds,self.agents)
        self.destination_started=torch.zeros(shape,dtype=torch.long,device=self.device)
        self.destination_progress_step=torch.zeros_like(self.destination_started)
        self.destination_best_route_m=torch.full(shape,float('inf'),device=self.device)
        self.destination_failures=torch.zeros_like(self.destination_started)
        self.destination_retired=torch.zeros_like(self.destination_started)
        self.destination_retire_reason=torch.zeros_like(self.destination_started)
        self.destination_cold_centers=torch.zeros(*shape,int(self.cfg['failure_slots']),3,device=self.device)
        self.destination_cold_until=torch.zeros(*shape,int(self.cfg['failure_slots']),dtype=torch.long,device=self.device)
        self.destination_cold_cursor=torch.zeros_like(self.destination_started)

    def reset_indices(self,ids):
        super().reset_indices(ids)
        for name in ('destination_started','destination_progress_step','destination_failures',
                     'destination_retired','destination_retire_reason','destination_cold_centers',
                     'destination_cold_until','destination_cold_cursor'):
            getattr(self,name)[ids]=0
        self.destination_best_route_m[ids]=float('inf')

    def _retire_destination(self,w,a,time,reason):
        if not len(w):return
        slot=self.destination_cold_cursor[w,a]%int(self.cfg['failure_slots'])
        self.destination_cold_centers[w,a,slot]=self.destination[w,a]
        seconds=(self.cfg['destination_arrival_cooldown_seconds'] if reason==4 else
                 self.cfg['destination_cooldown_seconds'])
        self.destination_cold_until[w,a,slot]=time[w,a]+round(seconds*self.hz)
        self.destination_cold_cursor[w,a]+=1;self.destination_retired[w,a]+=1
        self.destination_retire_reason[w,a]=reason
        self.destination_valid[w,a]=False;self.destination_best_route_m[w,a]=float('inf')
        self.destination_failures[w,a]=0
        if self.cleanup is not None and reason in (1,2,3):
            for ww,aa in zip(w.tolist(),a.tolist()):
                self.cleanup.retire(ww,aa,int(time[ww,aa]),2)

    def _prepare_destination(self,states,active_regions,time,world_mask):
        job_changed=torch.zeros_like(self.valid)
        if self.cleanup is not None:
            job_changed=self.cleanup.changed.clone()
            if world_mask is not None:job_changed&=world_mask[:,None]
            self.cleanup.changed[job_changed]=False
            self.destination_valid[job_changed]=False
        active=self.destination_valid&(self.kind==2)&(self.regions==active_regions)
        if world_mask is not None:active&=world_mask[:,None]
        age=(time-self.destination_started)/self.hz
        no_progress=(time-self.destination_progress_step)/self.hz
        limit=torch.full_like(age,float(self.cfg['destination_timeout_seconds']))
        if self.cleanup is not None:
            limit=torch.where(self.cleanup.active,limit.new_tensor(self.cleanup.cfg['task_timeout_seconds']),limit)
        arrived=active&(torch.linalg.vector_norm(states[...,:3]-self.destination,dim=-1)<3.)
        expired=active&~arrived&((age>=limit)|
                               (no_progress>=self.cfg['destination_stagnation_seconds']))
        for mask,reason in [(arrived,4),(expired&(age>=limit),2),
                            (expired&(age<limit),1)]:
            rows=torch.nonzero(mask,as_tuple=False)
            if len(rows):self._retire_destination(rows[:,0],rows[:,1],time,reason)
        return arrived|expired|job_changed,expired

    def _held(self,elapsed):
        minimum=torch.where(self.kind>=2,elapsed.new_tensor(self.cfg['transfer_minimum_hold_seconds']),
                            elapsed.new_tensor(self.cfg['minimum_hold_seconds']))
        return elapsed>=minimum

    def _reached(self,distance):
        radius=torch.where(self.kind>=2,distance.new_tensor(self.cfg['transfer_reached_distance_m']),
                           distance.new_tensor(self.cfg['reached_distance_m']))
        return distance<=radius

    def _record_failure(self,w,a,time):
        view=self.valid[w,a]
        if bool(view.any()):super()._record_failure(w[view],a[view],time)
        # Failed motion is not evidence that every viewpoint beside the route
        # has no information. Only observation failures cool local view patches.
        self.failed_assignments[w[~view],a[~view]]+=1
        route=(self.kind[w,a]==2)&self.destination_valid[w,a]
        rw,ra=w[route],a[route]
        self.destination_failures[rw,ra]+=1
        exhausted=self.destination_failures[rw,ra]>=self.cfg['destination_max_failures']
        self._retire_destination(rw[exhausted],ra[exhausted],time,3)

    def _transfer_target_exclusions(self,w,a):
        active=self.destination_cold_until[w,a]>self.current_steps[w,a]
        remote=self.destination_cold_centers[w,a,active].cpu().numpy()
        return [(center,self.cfg['destination_failure_radius_m']) for center in remote]

    def _accept_route_result(self,w,a,result):
        if result is None:return None
        point,goal,kind,details=result
        if kind==2:
            new=(not bool(self.destination_valid[w,a]) or
                 float(torch.linalg.vector_norm(torch.as_tensor(goal[:2],device=self.device)-self.destination[w,a,:2]))>3.)
            now=self.current_steps[w,a]
            remaining=float(details['remaining_route_m'])
            if new:
                self.destination_started[w,a]=now;self.destination_progress_step[w,a]=now
                self.destination_best_route_m[w,a]=remaining;self.destination_failures[w,a]=0
            elif remaining<float(self.destination_best_route_m[w,a])-self.cfg['destination_progress_m']:
                self.destination_best_route_m[w,a]=remaining;self.destination_progress_step[w,a]=now
            if self.cleanup is not None:self.cleanup.note_route(w,a,remaining,int(now))
        return point,goal,kind

    def _need_transfer(self,failed,boundary,w,a,valid):
        # A feasible, non-cooling, information-bearing observation wins over
        # an old transfer job. The local outcome guard still rejects zero gain.
        return ~valid

    def _after_selection(self,w,a,kind):
        local=kind!=2
        self.destination_valid[w[local],a[local]]=False
        self.destination_failures[w[local],a[local]]=0
        if self.cleanup is not None:
            for ww,aa,mode in zip(w.tolist(),a.tolist(),kind.tolist()):
                if mode==1:self.cleanup.note_route(ww,aa,0.,int(self.current_steps[ww,aa]),observing=True)
