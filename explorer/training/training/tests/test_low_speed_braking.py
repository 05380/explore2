"""Regression from the actual C1b WAIT request; no simulated map substitution."""
import json
from pathlib import Path
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,OCCUPIED,UNKNOWN
from racer_rmappo.native_trajectory import VehicleLimits,plan_braking_trajectory,ObservedMapGeometry,certify_trajectory


def captured():
    p=Path(__file__).parent/'fixtures/low_speed_wait_stop'
    m=json.loads(p.with_suffix('.json').read_text());mc=m['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(p.with_suffix('.npz')) as d:
        snap=MapSnapshot(spec,m['episode_id'],m['map_revision'],m['time_s'],d['state'],d['sensor_seen'],d['trusted_launch'])
    return m,snap,VehicleLimits.from_config(m['vehicle'])


def plan(m,snap,limits,**kw):
    return plan_braking_trajectory(snap,m['position_m'],m['velocity_mps'],m['yaw_rad'],m['yaw_rate_rps'],m['time_s'],limits,
        tracking_margin=m['tracking_margin_m'],acceleration_fraction=kw.pop('fraction',m['acceleration_fraction']),**kw)


def test_actual_low_speed_wait_certified_without_relaxing_limits():
    m,snap,limits=captured();before=snap.state.copy();t,cert=plan(m,snap,limits)
    assert t is not None and cert['passed']
    assert cert['shortened_brake']['nominal_rejection']==m['original_rejection']
    assert t.duration==pytest.approx(.25)
    assert t.derivative_bounds()['acceleration']<=limits.acceleration*.5
    assert certify_trajectory(t,ObservedMapGeometry(snap),limits,tracking_margin=.15)['passed']
    np.testing.assert_allclose(t.sample(t.start_time).velocity,m['velocity_mps'],atol=1e-9)
    np.testing.assert_allclose(t.sample(t.end_time).velocity,0,atol=1e-9)
    assert t.sample(t.start_time).yaw_rate==pytest.approx(m['yaw_rate_rps'])
    np.testing.assert_array_equal(snap.state,before)


@pytest.mark.parametrize('state',[OCCUPIED,UNKNOWN])
def test_compact_stop_still_rejects_blocked_or_unknown_start(state):
    m,snap,limits=captured();snap.state[snap.spec.index(m['position_m'])]=state
    t,cert=plan(m,snap,limits)
    assert t is None and not cert['passed']


def test_lower_acceleration_limit_cannot_be_bypassed_by_compact_stop():
    m,snap,limits=captured();t,cert=plan(m,snap,limits,fraction=.1)
    assert t is None and not cert['passed']
