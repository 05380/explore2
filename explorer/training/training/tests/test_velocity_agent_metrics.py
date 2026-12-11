import pytest
import torch

from racer_rmappo.velocity_agent_metrics import PerAgentVelocityMetrics


def measurement():
    v=torch.zeros(2,2,3);v[:,0,0]=-.02;v[:,1,0]=.12
    return dict(position_local=torch.tensor([[[1.,0.,1.],[2.,0.,1.]],[[3.,0.,1.],[4.,0.,1.]]]),
                velocity_local=v.clone(),body_velocity_local_mps=v.clone(),home_coverage=torch.full((2,2),.1),
                command_body_velocity_mps=v.clone(),measured_yaw_rate_rps=torch.zeros(2,2))


def test_small_reverse_is_visible_below_the_old_threshold():
    tracker=PerAgentVelocityMetrics(2,"cpu");data=measurement();before=data['velocity_local'].clone()
    tracker.observe(data);r=tracker.report()['agents']
    assert r[0]['slow_reverse_fraction_below_minus_0_005']==1
    assert r[0]['reverse_fraction_below_minus_0_05']==0
    assert r[0]['mean_body_vx_mps']==pytest.approx(-.02)
    assert r[1]['slow_reverse_fraction_below_minus_0_005']==0
    assert r[1]['mean_body_vx_mps']==pytest.approx(.12)
    assert torch.equal(data['velocity_local'],before)


def test_radius_history_survives_world_reset_without_mixing_agents():
    tracker=PerAgentVelocityMetrics(2,"cpu");data=measurement();tracker.observe(data)
    data['position_local'].zero_();tracker.observe(data)
    r=tracker.report()['agents']
    assert r[0]['mean_max_radius_m']==2 and r[0]['minimum_max_radius_m']==1
    assert r[1]['mean_max_radius_m']==3 and r[1]['minimum_max_radius_m']==2


def test_empty_metrics_cannot_claim_an_evaluation():
    with pytest.raises(ValueError,match="no per-agent"):
        PerAgentVelocityMetrics(2,"cpu").report()
