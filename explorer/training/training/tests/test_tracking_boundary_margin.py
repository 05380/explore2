import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from racer_rmappo.native_trajectory import tracking_reference_bounds,certify_flight_bounds,plan_braking_trajectory
from racer_rmappo.candidate_env import CandidateEnv
from test_native_trajectory import scene,limits,line
from diagnose_flight_boundary import replay
from audit_vector_candidate_ppo import audit_plan_flight_bounds


def test_captured_overshoot_reference_is_rejected_and_inset_route_certifies():
    m,t,l,result=replay(Path(__file__).parent/'fixtures/tracking_boundary_overshoot')
    assert all(result['checks'].values()),result
    assert result['old_sampled_max_x_m']==pytest.approx(9.49)
    assert result['new_sampled_max_x_m']<=9.35
    assert certify_flight_bounds(t,m['reference_flight_bounds'])['passed']
    np.testing.assert_allclose(t.sample(t.start_time).position,m['state']['position_m'],atol=1e-8)
    np.testing.assert_allclose(t.sample(t.start_time).velocity,m['state']['linear_velocity_mps'],atol=1e-8)


@pytest.mark.parametrize('margin',[-1,float('nan'),float('inf'),5.])
def test_invalid_or_collapsed_tracking_box_is_rejected(margin):
    with pytest.raises(ValueError):tracking_reference_bounds(([-5,-5,1],[5,5,9]),margin)


def test_reference_tracking_tube_stays_inside_physical_bounds():
    physical=np.array([[-9.5,-9.5,.5],[9.5,9.5,4.5]])
    lo,hi=tracking_reference_bounds(physical,.15)
    for signs in np.ndindex(2,2,2):
        corner=np.where(signs,hi,lo)
        for direction in np.r_[np.eye(3),-np.eye(3)]:
            actual=corner+.15*direction
            assert np.all(actual>=physical[0]-1e-12) and np.all(actual<=physical[1]+1e-12)
    np.testing.assert_array_equal(physical,[[-9.5,-9.5,.5],[9.5,9.5,4.5]])


def test_environment_shares_inset_box_across_candidates_routing_and_execution(monkeypatch):
    task=yaml.safe_load((Path(__file__).parents[2]/'configs/exploration_v5_task_completion.yaml').read_text())
    monkeypatch.setattr(CandidateEnv,'reset',lambda self,initial=False:None)
    physical=([-9.5,-9.5,.5],[9.5,9.5,4.5]);report={}
    env=CandidateEnv(SimpleNamespace(control_hz=20),task,None,None,limits(),camera={},bounds=physical,report=report)
    np.testing.assert_allclose(env.bounds,[[-9.35,-9.35,.65],[9.35,9.35,4.35]])
    assert env.routing_kwargs['bounds'] is env.bounds
    assert env.physical_bounds is physical and report['flight_bound_protocol']=='tracking_tube_v2'


def test_braking_must_also_reserve_tracking_margin():
    box=tracking_reference_bounds(([-5,-5,1],[5,5,9]),.15)
    t,r=plan_braking_trajectory(scene(),[4.84,0,5],[.2,0,0],0,0,0,limits(),flight_bounds=box)
    assert t is None and r['reason']=='FLIGHT_BOUNDS_UNCERTIFIED'
    t,r=plan_braking_trajectory(scene(),[4.6,0,5],[.2,0,0],0,0,0,limits(),flight_bounds=box)
    assert t is not None and r['passed']
    assert t.positions[:,0].max()<=4.85


def checked_report():
    lo,hi=[-5,-5,1],[5,5,9];ref=tracking_reference_bounds((lo,hi),.15);t=line([0,0,5],[1,0,5])
    return dict(flight_bound_protocol='tracking_tube_v2',task_config={'planning':{'tracking_margin_m':.15}},
        config={'scene':{'flight_bounds_min_m':lo,'flight_bounds_max_m':hi}},
        reference_flight_bounds=dict(lower_m=ref[0].tolist(),upper_m=ref[1].tolist(),physical_lower_m=lo,physical_upper_m=hi,tracking_margin_m=.15),
        plans=[dict(trajectory=t.to_dict(),certificate={'flight_bounds':certify_flight_bounds(t,ref)})],
        trace=[dict(reference_position_m=[1,0,5])],decisions=[dict(batch={'slots':[{'position_m':[1,0,5]},None]})])


@pytest.mark.parametrize('mutate',[
    lambda r:r['plans'][0]['trajectory']['position_controls'][5].__setitem__(0,4.9),
    lambda r:r['trace'][0].__setitem__('reference_position_m',[4.9,0,5]),
    lambda r:r['decisions'][0]['batch']['slots'][0].__setitem__('position_m',[4.9,0,5]),
    lambda r:r.__setitem__('flight_bound_protocol','control_hull_v1'),
    lambda r:r['reference_flight_bounds'].__setitem__('tracking_margin_m',0.),
])
def test_independent_audit_rejects_missing_margin_and_false_metadata(mutate):
    r=checked_report();assert audit_plan_flight_bounds(r,'tracking_tube_v2')['passed']
    mutate(r);assert not audit_plan_flight_bounds(r,'tracking_tube_v2')['passed']
