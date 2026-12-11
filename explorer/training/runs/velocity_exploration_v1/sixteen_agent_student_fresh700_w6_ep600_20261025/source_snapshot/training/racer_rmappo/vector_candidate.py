"""Synchronous candidate transitions over one physical clock.

The environment generators perform independent planning/map/reward work; only
this scheduler advances the batched controller. All worlds stop at an ending control boundary and then use JOINT reset;
this does not implement independent asynchronous camera reset.
"""
import math
import time


class VectorProbeView:
    def __init__(self,probe,index):
        self.shared=probe;self.index=index;self.timing=probe.timing
        self.control_hz=probe.control_hz;self.physics_dt=probe.physics_dt
        self.prepared_reset=False;self.defer_observation=True

    def telemetry(self):return self.shared.telemetry_batch()[self.index]

    def step_trajectory(self,*args):raise RuntimeError('vector environments must use shared scheduler')

    def reset(self):
        if not self.prepared_reset:raise RuntimeError('joint reset must be prepared first')

    def synchronize_pose_to_renderer(self,controls):
        if not self.prepared_reset or controls!=1:raise RuntimeError('unprepared joint reset')
        self.prepared_reset=False
        return self.telemetry()


def observe_synchronized(envs):
    """Build equal-geometry map morphology as one Torch batch, then encode.

    Candidate routing and A* remain per-world CPU graph searches.  This helper
    only crosses the device boundary for regular dense voxel operations whose
    scalar and batched meanings are regression-tested as exactly equal.
    """
    envs=list(envs)
    if not envs:return []
    waiting=[env for env in envs if env.pending is None]
    if waiting:
        compatible=all(
            env.mapper.spec==waiting[0].mapper.spec and
            env.clearance==waiting[0].clearance and
            env.clearance_mode==waiting[0].clearance_mode and
            all((a==b).all() for a,b in zip(env.bounds,waiting[0].bounds))
            for env in waiting)
        if compatible:
            from .batched_map_ops import numpy_map_features
            snapshots=[env.mapper.snapshot() for env in waiting]
            shared=getattr(waiting[0].probe,'shared',None)
            device=getattr(shared,'device',None)
            started=time.perf_counter()
            features=numpy_map_features(snapshots,waiting[0].clearance,
                waiting[0].bounds,waiting[0].clearance_mode,device=device)
            share=(time.perf_counter()-started)/len(waiting)
            for env,snapshot,(safe,frontier) in zip(waiting,snapshots,features):
                env._prepared_map_features=dict(episode_id=snapshot.episode_id,
                    map_revision=snapshot.revision,safe=safe,frontier=frontier)
                env._prepared_map_wall_s=share
    return [env.observe() for env in envs]


def step_synchronized(probe,envs,actions,batch_ids):
    """Stop all streams at the first ending, without another physics tick.

    Healthy peers return their accumulated reward and real pre-reset successor.
    They are truncated, never turned into successful or failed terminals.
    """
    from .vector_episode import PeerEpisodeBarrier
    if len(envs)!=probe.n or len(actions)!=probe.n or len(batch_ids)!=probe.n:raise ValueError('batch shape mismatch')
    if any(e.done for e in envs):raise ValueError('reset finished worlds before sampling')
    if len({e.controls_per_decision for e in envs})!=1:raise ValueError('decision clocks must agree')
    begin=probe.timing.physics_time_s;streams=[];refs=[None]*probe.n;results=[None]*probe.n
    finished=[False]*probe.n;controls=0
    def advance(i,state=None,initial=False,barrier=False):
        try:
            if barrier:refs[i]=streams[i].throw(PeerEpisodeBarrier())
            elif initial:refs[i]=next(streams[i])
            else:refs[i]=streams[i].send(state)
        except StopIteration as end:
            finished[i]=True;results[i]=end.value
        if barrier and not finished[i]:raise RuntimeError('world ignored control barrier')
    try:
        # Even zero-duration planning failures finalize all sampled decisions.
        for e,a,b in zip(envs,actions,batch_ids):streams.append(e.step_stream(int(a),b))
        for i in range(probe.n):advance(i,initial=True)
        while not any(finished) and controls<envs[0].controls_per_decision:
            states=probe.step_trajectories(list(refs));controls+=1
            if len(states)!=probe.n:raise RuntimeError('batched telemetry shape mismatch')
            for i,state in enumerate(states):advance(i,state)
        early=controls<envs[0].controls_per_decision
        if not all(finished):
            if not any(finished):raise RuntimeError('unfinished world after decision budget')
            if not any(r is not None and (r[2] or r[3]) for r in results):
                raise RuntimeError('asynchronous stream ended without an episode ending')
            for i in range(probe.n):
                if not finished[i]:advance(i,barrier=True)
        elapsed=probe.timing.physics_time_s-begin
        expected=controls/envs[0].controls_per_decision
        if not math.isclose(elapsed,expected,abs_tol=1e-7):raise RuntimeError('shared clock/control count mismatch')
        if any(not math.isclose(r[-1]['elapsed_s'],elapsed,abs_tol=1e-7) for r in results):raise RuntimeError('per-world elapsed time mismatch')
        if early and any(not(r[2] or r[3]) for r in results):raise RuntimeError('short transition must end its episode')
        deferred=[i for i,row in enumerate(results) if row[0] is None and not row[2]]
        if deferred:
            successors=observe_synchronized([envs[i] for i in deferred])
            for i,observation in zip(deferred,successors):
                row=list(results[i]);row[0]=observation;results[i]=tuple(row)
        return results
    finally:
        for stream in streams:stream.close()
