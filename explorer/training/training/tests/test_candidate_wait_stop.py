import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from racer_rmappo.candidate_env import CandidateEnv
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,OCCUPIED
from racer_rmappo.native_trajectory import VehicleLimits,BSplineTrajectory


def captured(fixture="moving_wait_stop"):
    path=Path(__file__).parent/'fixtures'/f'{fixture}.npz';m=json.loads(path.with_suffix('.json').read_text());mc=m['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(path) as d:snap=MapSnapshot(spec,m['episode_id'],m['map_revision'],m['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
    limits=VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))
    t=m['previous_trajectory'];trajectory=BSplineTrajectory(t['knots'],t['position_controls'],t['yaw_controls'],t['start_time_s'],drone_id=t['drone_id'],trajectory_id=t['trajectory_id'],episode_id=t['episode_id'],map_revision=t['map_revision'],frame_id=t['frame_id'])
    env=CandidateEnv.__new__(CandidateEnv);env.trajectory=trajectory;env.mode='EXECUTING';env.active=object();env.state=m['state'];env.margin=.15;env.clearance=m['required_clearance_m']
    env.bounds=(spec.origin,spec.upper)
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=m['time_s']))
    env.mapper=SimpleNamespace(snapshot=lambda:snap,revision=snap.revision,episode_id=snap.episode_id)
    env.report={'events':[],'plans':[]};env.failure=None;env.limits=limits;env.drone_id='collector_0';env.safety_overrides=0
    env.pc=dict(certified_wait_stop_max_s=2.,braking_acceleration_fraction=.5,reference_acceleration_fraction=.7)
    def finish(reason):env.active=None;env.finished_reason=reason
    env._finish_active=finish
    return env,snap


def test_captured_wait_falls_back_to_same_bounded_certified_stop():
    env,snap=captured();old=env.trajectory;before=snap.state.copy()
    assert env._brake('WAIT') and env.failure is None
    assert env.trajectory is old and env.mode=='BRAKING' and env.active is None and env.finished_reason=='WAIT'
    assert env.safety_overrides==1 and env.certified_revision==snap.revision
    assert env.report['plans'][0]['certificate']['reason']=='BLOCKED_OR_UNKNOWN'
    assert env.report['plans'][1]['certificate']['passed']
    assert 0<env.report['events'][0]['remaining_reference_s']<=2
    np.testing.assert_array_equal(before,snap.state)


def test_default_disabled_reproduces_recorded_failure():
    env,_=captured();env.pc.pop('certified_wait_stop_max_s')
    assert not env._brake('WAIT') and env.failure=='NO_SAFE_BRAKE'


@pytest.mark.parametrize('case',['blocked','tracking','stale_episode','stale_map','too_long','no_active_goal','wrong_mode','moving_endpoint'])
def test_retained_stop_cannot_bypass_current_constraints(case):
    env,snap=captured()
    if case=='blocked':snap.state[snap.spec.index(env.trajectory.sample(env.trajectory.end_time).position)]=OCCUPIED
    elif case=='tracking':env.state=dict(env.state,position_m=[5.,5.,2.5])
    elif case=='stale_episode':env.trajectory.episode_id='other'
    elif case=='stale_map':env.trajectory.map_revision=snap.revision+1
    elif case=='too_long':env.pc['certified_wait_stop_max_s']=1.
    elif case=='no_active_goal':env.active=None
    elif case=='wrong_mode':env.mode='HOLDING'
    elif case=='moving_endpoint':
        original=env.trajectory.sample
        def sample(t):
            r=original(t)
            if t==env.trajectory.end_time:r.velocity[0]=.1
            return r
        env.trajectory.sample=sample
    assert env._certified_wait_stop() is None


def test_map_invalidation_never_uses_this_voluntary_wait_fallback():
    env,_=captured()
    assert not env._brake('MAP_INVALIDATED') and env.failure=='NO_SAFE_BRAKE'
    assert not env.report['events']


def test_recorded_endpoint_wait_retains_safe_reference_without_new_goal():
    env,snap=captured('endpoint_wait_stop');old=env.trajectory;before=snap.state.copy()
    assert env.now>old.end_time
    assert env._brake('WAIT') and env.failure is None
    assert env.trajectory is old and env.mode=='BRAKING' and env.active is None
    assert env.finished_reason=='WAIT' and env.safety_overrides==1
    certificate=env.report['plans'][-1]['certificate']
    assert certificate['passed'] and certificate['endpoint_hold']
    assert certificate['remaining_reference_s']==0
    assert certificate['checked_map_revision']==snap.revision
    assert certificate['tracking_margin_m']==.15
    np.testing.assert_array_equal(before,snap.state)


@pytest.mark.parametrize('case',['blocked','unknown','tracking','nonfinite_position','fast','nonfinite_velocity',
    'stale_episode','stale_map','stale_frame','moving_endpoint','disabled'])
def test_endpoint_wait_cannot_bypass_safety(case):
    env,snap=captured('endpoint_wait_stop')
    if case in ('blocked','unknown'):
        from racer_rmappo.exploration_mapping import UNKNOWN
        snap.state[snap.spec.index(env.trajectory.sample(env.now).position)]=OCCUPIED if case=='blocked' else UNKNOWN
    elif case=='tracking':env.state=dict(env.state,position_m=[5.,5.,2.5])
    elif case=='nonfinite_position':env.state=dict(env.state,position_m=[float('nan'),0.,2.5])
    elif case=='fast':env.state=dict(env.state,linear_velocity_mps=[.11,0.,0.])
    elif case=='nonfinite_velocity':env.state=dict(env.state,linear_velocity_mps=[float('nan'),0.,0.])
    elif case=='stale_episode':env.trajectory.episode_id='other'
    elif case=='stale_map':env.trajectory.map_revision=snap.revision+1
    elif case=='stale_frame':env.trajectory.frame_id='other'
    elif case=='moving_endpoint':
        original=env.trajectory.sample
        def sample(t):
            r=original(t);r.velocity[0]=.1;return r
        env.trajectory.sample=sample
    elif case=='disabled':env.pc['certified_wait_stop_max_s']=0
    assert env._certified_wait_stop() is None


def test_endpoint_wait_disabled_and_map_invalidation_still_abort():
    for reason in ('WAIT','MAP_INVALIDATED'):
        env,_=captured('endpoint_wait_stop')
        if reason=='WAIT':env.pc['certified_wait_stop_max_s']=0
        assert not env._brake(reason) and env.failure=='NO_SAFE_BRAKE'
        assert not env.report['events']
