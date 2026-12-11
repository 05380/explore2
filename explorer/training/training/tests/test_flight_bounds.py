import sys
from pathlib import Path
import numpy as np
import pytest
from racer_rmappo.native_trajectory import within_flight_bounds,certify_flight_bounds,plan_braking_trajectory
from test_native_trajectory import scene,limits,line
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from diagnose_flight_boundary import replay
from audit_vector_candidate_ppo import audit_plan_flight_bounds


def test_real_failed_turn_is_rejected_and_replanned_with_same_initial_velocity():
    m,t,l,r=replay(Path(__file__).parent/'fixtures/flight_boundary_turn')
    assert all(r['checks'].values()),r
    assert r['old_sampled_max_y_m']>9.5002
    assert r['new_sampled_max_y_m']<=9.5
    assert certify_flight_bounds(t,m['flight_bounds'])['passed']
    np.testing.assert_allclose(t.sample(t.start_time).position,m['state']['position_m'],atol=1e-8)
    np.testing.assert_allclose(t.sample(t.start_time).acceleration,0.,atol=1e-8)
    np.testing.assert_allclose(t.sample(t.end_time).position,m['route']['points'][-1],atol=1e-8)


def test_braking_cannot_drift_across_the_flight_box():
    box=([-5,-5,1],[5,5,9]);s=scene();l=limits()
    t,r=plan_braking_trajectory(s,[4.99,0,5],[.2,0,0],0,0,0,l,flight_bounds=box)
    assert t is None and r['reason']=='FLIGHT_BOUNDS_UNCERTIFIED'
    t,r=plan_braking_trajectory(s,[4.95,0,5],[.2,0,0],0,0,0,l,flight_bounds=box)
    assert t is not None and r['passed'] and r['shortened_brake']
    assert certify_flight_bounds(t,box)['passed']


def test_stationary_boundary_roundoff_is_distinct_from_real_overshoot():
    box=([-5,-5,1],[5,5,9]);t=line([5,0,5],[5,0,5])
    assert certify_flight_bounds(t,box)['passed']
    for time in np.linspace(0,t.duration,101):assert within_flight_bounds(t.sample(time).position,box)
    assert not within_flight_bounds([5.00001,0,5],box)


@pytest.mark.parametrize('box',[([0,0,0],[0,1,1]),([0,0,0],[float('nan'),1,1]),([0,0],[1,1])])
def test_invalid_bounds_are_rejected(box):
    with pytest.raises(ValueError):within_flight_bounds([0,0,0],box)


def test_independent_auditor_rejects_controls_behind_a_false_certificate():
    box=([-5,-5,1],[5,5,9]);t=line([0,0,5],[1,0,5]);cert=certify_flight_bounds(t,box)
    r=dict(config={'scene':{'flight_bounds_min_m':box[0],'flight_bounds_max_m':box[1]}},
        plans=[dict(trajectory=t.to_dict(),certificate={'flight_bounds':cert})],trace=[{'reference_position_m':[0,0,5]}])
    assert audit_plan_flight_bounds(r)['passed']
    r['plans'][0]['trajectory']['position_controls'][5][0]=5.001
    assert not audit_plan_flight_bounds(r)['passed']


def test_single_drone_reference_guard_uses_config_not_cuda_bound_arrays():
    from types import SimpleNamespace
    from racer_rmappo.isaac_single_env import IsaacSingleDroneProbe
    from racer_rmappo.physics_timing import PhysicsTimingAudit
    class DeviceOnlyBounds:
        def __array__(self,*args,**kwargs):raise AssertionError('implicit device-to-NumPy conversion')
    p=IsaacSingleDroneProbe.__new__(IsaacSingleDroneProbe)
    p.timing=PhysicsTimingAudit(1/120,6);p.physics_dt=1/120;p.physics_steps_per_action=6
    p.cfg={'scene':{'flight_bounds_min_m':[-5,-5,1],'flight_bounds_max_m':[5,5,9]}}
    p.bounds_min=p.bounds_max=DeviceOnlyBounds()
    ref=SimpleNamespace(position=np.array([5.01,0,5]),velocity=np.zeros(3),acceleration=np.zeros(3),yaw=0.,yaw_rate=0.)
    with pytest.raises(ValueError,match='outside flight bounds'):p.step_trajectory(SimpleNamespace(sample=lambda _:ref),limits())
    assert p.timing.physics_steps==0
