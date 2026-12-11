from types import SimpleNamespace
import pytest
from racer_rmappo.vector_candidate import step_synchronized
from racer_rmappo.vector_episode import PeerEpisodeBarrier,finish_joint_episode


class Probe:
    n=4
    def __init__(self):self.timing=SimpleNamespace(physics_time_s=0.);self.calls=[]
    def step_trajectories(self,refs):
        self.calls.append(refs);self.timing.physics_time_s+=.05
        return [dict(env_id=i,token=r) for i,r in enumerate(refs)]


class Env:
    controls_per_decision=20;done=False
    def __init__(self,i,early=20):
        self.i=i;self.early=early;self.states=[];self.closed=False;self.report={'episodes':[{}]}
    def step_stream(self,a,b):
        assert b==str(self.i)
        barrier=False
        try:
            for c in range(self.early):
                try:state=yield (self.i,a,c)
                except PeerEpisodeBarrier:barrier=True;break
                assert state['env_id']==self.i
                self.states.append(state)
            failed=self.early<20 and not barrier;self.done=failed or barrier
            duration=len(self.states)*.05
            info=dict(elapsed_s=duration,end_time_s=duration,terminated=failed,truncated=barrier,successful=False)
            if barrier:info['truncation_reason']='PEER_CONTROL_BARRIER'
            return None if failed else 'real_final_observation',a,failed,barrier,info
        finally:self.closed=True


def test_four_worlds_get_one_second_and_no_cross_world_state_or_action():
    p=Probe();envs=[Env(i) for i in range(4)]
    rows=step_synchronized(p,envs,[3,7,64,65],['0','1','2','3'])
    assert len(p.calls)==20 and p.timing.physics_time_s==pytest.approx(1.)
    assert all(e.closed and len(e.states)==20 for e in envs)
    assert [r[1] for r in rows]==[3,7,64,65]
    assert p.calls[8]==[(0,3,8),(1,7,8),(2,64,8),(3,65,8)]


@pytest.mark.parametrize('fail_at',[0,1,3,4,19])
@pytest.mark.parametrize('world',[0,1,3])
def test_asynchronous_failure_stops_clock_without_fake_rollout_padding(fail_at,world):
    p=Probe();envs=[Env(i,early=fail_at if i==world else 20) for i in range(4)]
    rows=step_synchronized(p,envs,[0]*4,['0','1','2','3'])
    rows,sources=finish_joint_episode(envs,rows)
    assert sources==[world]
    assert len(p.calls)==fail_at and all(e.closed and e.done and len(e.states)==fail_at for e in envs)
    assert [r[2] for r in rows]==[i==world for i in range(4)]
    assert [r[3] for r in rows]==[i!=world for i in range(4)]
    assert all(r[-1]['elapsed_s']==pytest.approx(fail_at*.05) for r in rows)
    assert all(r[0]=='real_final_observation' for i,r in enumerate(rows) if i!=world)


@pytest.mark.parametrize('bad',['nan','speed','vertical','acceleration','yaw_rate','bounds'])
def test_batched_references_rejected_before_any_physics_step(bad):
    import numpy as np
    from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
    from racer_rmappo.physics_timing import PhysicsTimingAudit
    p=IsaacVectorProbe.__new__(IsaacVectorProbe);p.n=4;p.timing=PhysicsTimingAudit(1/120,6)
    p.cfg={'scene':{'flight_bounds_min_m':[-5,-5,.5],'flight_bounds_max_m':[5,5,4.5]}}
    p.limits=SimpleNamespace(speed=2.,ascent=.5,descent=.5,acceleration=2.,yaw_rate=1.)
    def ref():return SimpleNamespace(position=np.array([0.,0.,2.5]),velocity=np.zeros(3),acceleration=np.zeros(3),yaw=0.,yaw_rate=0.)
    refs=[ref() for _ in range(4)];r=refs[2]
    if bad=='nan':r.position[0]=np.nan
    elif bad=='speed':r.velocity[0]=2.01
    elif bad=='vertical':r.velocity[2]=.51
    elif bad=='acceleration':r.acceleration[0]=2.01
    elif bad=='yaw_rate':r.yaw_rate=1.01
    else:r.position[0]=5.01
    trajectories=[SimpleNamespace(sample=lambda t,r=r:r) for r in refs];before=p.timing.snapshot()
    with pytest.raises(ValueError):p.step_trajectories(trajectories)
    assert p.timing.snapshot()==before
