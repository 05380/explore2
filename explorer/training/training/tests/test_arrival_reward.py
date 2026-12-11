"""Arrival shaping is fixed, bounded and independent of IDs/yaw/map novelty."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from racer_rmappo.exploration_reward import ArrivalLedger,MeasuredProgressReward,ARRIVAL_VERSION
from racer_rmappo.outcome_env import OutcomeCandidateEnv
from racer_rmappo.exploration_mapping import MapSpec

CONFIG=dict(version=ARRIVAL_VERSION,connected_weight_per_m3=.2,voluntary_abandon_cost=.1,
            arrival_bonus=.2,max_arrivals_per_episode=10)


def test_reward_is_fixed_without_information_and_episode_bounded():
    rule=MeasuredProgressReward.from_config(CONFIG)
    value,parts=rule.compose({'time':-.02},0,.5,switched=False,wait_abandonments=0,new_arrivals=1)
    assert value==pytest.approx(.18) and parts['candidate_arrival']==.2
    ledger=ArrivalLedger((0,0,0),10)
    events=[ledger.record(i,(i,0,0)) for i in range(20)]
    assert sum(e['credited'] for e in events)==10
    assert events[0]['reason']=='INITIAL_CELL' and events[-1]['reason']=='EPISODE_CAP'
    assert sum(e['credited']*.2 for e in events)==pytest.approx(2.)


def test_no_reward_farming_by_goal_ids_repeated_frames_or_revisits():
    ledger=ArrivalLedger((0,0,0),10)
    assert ledger.record(0,(1,0,0))['credited']
    assert ledger.record(0,(1,0,0)) is None
    assert ledger.record(1,(1,0,0))['reason']=='REPEATED_CELL'
    assert ledger.record(2,(0,0,0))['reason']=='INITIAL_CELL'
    assert ArrivalLedger((0,0,0),10).record(0,(1,0,0))['credited']


@pytest.mark.parametrize('change',[dict(arrival_bonus=-.1),dict(arrival_bonus=True),dict(arrival_bonus=float('nan')),
    dict(max_arrivals_per_episode=0),dict(max_arrivals_per_episode=1.5),dict(max_arrivals_per_episode=True)])
def test_invalid_arrival_config(change):
    with pytest.raises(ValueError):MeasuredProgressReward.from_config(dict(CONFIG,**change))


def test_arrival_hook_records_once_and_ignores_candidate_identity():
    env=OutcomeCandidateEnv.__new__(OutcomeCandidateEnv)
    spec=MapSpec((0,0,0),(10,10,10),.5)
    env.arrival_ledger=ArrivalLedger((0,0,0),10);env._step_arrival_events=[]
    env.mapper=SimpleNamespace(snapshot=lambda:SimpleNamespace(spec=spec,revision=3))
    env.probe=SimpleNamespace(timing=SimpleNamespace(physics_time_s=2.))
    env.state={'position_m':[.75,.25,.25]};env.active=SimpleNamespace(position_m=(.75,.25,.25))
    env.goal_index=0;env.report={'goals':[{},{}]}
    env._on_pose_reached();env._on_pose_reached()
    assert len(env._step_arrival_events)==1 and env._step_arrival_events[0]['credited']
    env.goal_index=1;env._on_pose_reached()
    assert not env._step_arrival_events[-1]['credited']
    assert env.report['goals'][1]['first_arrival']['reason']=='REPEATED_CELL'


def test_independent_audit_finds_settled_arrival_not_nearby_or_fast_pass():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    from audit_measured_reward import reconstruct_arrivals
    spec=MapSpec((0,0,0),(10,10,10),.5)
    ep=dict(episode_id='a',initial_position_m=[.25,.25,.25])
    pose=dict(position_m=[.75,.25,.25],yaw_rad=0.)
    rows=[]
    for stamp,speed,yaw in [(1.,.2,0.),(2.,0.,.5),(3.,0.,0.)]:
        rows.append(dict(episode_id='a',time_s=stamp,mode='EXECUTING',trajectory_id='t',position_m=pose['position_m'],yaw_rad=yaw,speed_mps=speed,up_z=1.,finite=True,collision=False,out_of_bounds=False))
    r=dict(task_config=dict(execution=dict(goal_position_tolerance_m=.2,goal_yaw_tolerance_rad=.2,max_arrival_speed_mps=.1),exploration_reward=CONFIG),
        frames=[dict(stamp=dict(episode_id='a',time_s=t),fusion=dict(revision=int(t))) for t in [1.,2.,3.]],
        trace=rows,plans=[dict(trajectory=dict(trajectory_id='t',start_time_s=0.,duration_s=1.))],
        goals=[dict(episode_id='a',trajectory_id='t',pose=pose,start_time_s=0.,end_time_s=3.)])
    events=reconstruct_arrivals(r,ep,spec)
    assert len(events)==1 and events[0]['time_s']==3. and events[0]['credited']
    r['trace'][-1]['collision']=True
    assert reconstruct_arrivals(r,ep,spec)==[]
