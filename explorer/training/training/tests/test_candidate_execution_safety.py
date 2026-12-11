import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from racer_rmappo.candidate_env import CandidateEnv,actual_dynamics_violation
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,OCCUPIED
from racer_rmappo.native_trajectory import VehicleLimits,BSplineTrajectory,plan_braking_trajectory,certify_trajectory,ObservedMapGeometry


def captured():
    path=Path(__file__).parent/'fixtures/holding_plan_rejection.npz';m=json.loads(path.with_suffix('.json').read_text());mc=m['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(path) as d:snap=MapSnapshot(spec,m['episode_id'],m['map_revision'],m['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
    limits=VehicleLimits.from_config(yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v3_vehicle.yaml').read_text()))
    t=m['previous_trajectory'];trajectory=BSplineTrajectory(t['knots'],t['position_controls'],t['yaw_controls'],t['start_time_s'],
        drone_id=t['drone_id'],trajectory_id=t['trajectory_id'],episode_id=t['episode_id'],map_revision=t['map_revision'],frame_id=t['frame_id'])
    env=CandidateEnv.__new__(CandidateEnv);env.trajectory=trajectory;env.mode='HOLDING';env.active=None;env.state=m['state'];env.margin=.15;env.clearance=m['required_clearance_m']
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=m['time_s']))
    env.mapper=SimpleNamespace(snapshot=lambda:snap,revision=snap.revision);env.report={'events':[],'plans':[]};env.failure=None;env.limits=limits
    env.pc=dict(retain_certified_hold_on_plan_rejection=True,reference_acceleration_fraction=.7)
    env.bounds=(spec.origin,spec.upper)
    return env,snap,m


def test_compact_brake_certifies_but_existing_hold_still_takes_priority(monkeypatch):
    env,snap,m=captured();state=env.state
    brake,cert=plan_braking_trajectory(snap,state['position_m'],state['linear_velocity_mps'],state['yaw_rad'],
        state['substeps'][-1]['yaw_rate_rps'],env.now,env.limits,tracking_margin=.15,acceleration_fraction=.7)
    assert brake is not None and cert['passed']
    assert cert['shortened_brake']['nominal_rejection']['reason']=='BLOCKED_OR_UNKNOWN'
    assert brake.duration<1. and brake.derivative_bounds()['acceleration']<=env.limits.acceleration*.7
    assert certify_trajectory(brake,ObservedMapGeometry(snap),env.limits,tracking_margin=.15)['passed']
    old=env.trajectory;before=snap.state.copy()
    import racer_rmappo.candidate_env as module
    def forbidden(*args,**kwargs):raise AssertionError('must retain the already certified hold')
    monkeypatch.setattr(module,'plan_braking_trajectory',forbidden)
    assert env._brake('PLAN_REJECTED') and env.trajectory is old and env.failure is None
    assert env.mode=='HOLDING' and env.certified_revision==snap.revision
    np.testing.assert_array_equal(snap.state,before)
    event=env.report['events'][0]
    assert event['event']=='CERTIFIED_HOLD_RETAINED'
    assert event['center_clearance_m']>=event['required_center_clearance_m']


@pytest.mark.parametrize('case',['blocked','tracking','executing','active_goal','stale_episode','stale_map'])
def test_retaining_hold_never_bypasses_current_map_or_execution_constraints(case):
    env,snap,_=captured()
    if case=='blocked':snap.state[snap.spec.index(env.trajectory.sample(env.now).position)]=OCCUPIED
    elif case=='tracking':env.state=dict(env.state,position_m=[0.,0.,2.5])
    elif case=='executing':env.mode='EXECUTING'
    elif case=='active_goal':env.active=object()
    elif case=='stale_episode':env.trajectory.episode_id='other_episode'
    elif case=='stale_map':env.trajectory.map_revision=snap.revision+1
    assert not env._retain_certified_hold('PLAN_REJECTED')
    assert not env.report['events']


@pytest.mark.parametrize('field,value,quantity',[('acceleration_mps2',2.13769,'acceleration'),('velocity_mps',[2.1,0,0],'speed'),
    ('velocity_mps',[0,0,.51],'ascent'),('velocity_mps',[0,0,-.51],'descent'),('yaw_rate_rps',1.01,'yaw_rate')])
def test_actual_limits_checked_on_every_physics_substep(field,value,quantity):
    env,_,_=captured();safe=dict(time_s=1.,velocity_mps=[0,0,0],acceleration_mps2=0.,yaw_rate_rps=0.)
    bad=dict(safe,**{field:value});result=actual_dynamics_violation([safe,bad,safe],env.limits)
    assert result['quantity']==quantity and result['measured']>result['limit']
    assert actual_dynamics_violation([safe],env.limits) is None
