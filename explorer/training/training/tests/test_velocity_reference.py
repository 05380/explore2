import pytest
import torch

from racer_rmappo.velocity_reference import reference_mode, require_reference_compatibility
from racer_rmappo.velocity_observation import VelocityObservationBuilder
from racer_rmappo.gpu_exploration_map import ResponsibilityScheduler
from test_velocity_coverage_diagnostics import make_mapper


def test_reference_changes_require_explicit_transfer_and_legacy_defaults_are_preserved():
    legacy={}
    current={"mapping":{"reference_mode":"region_bearing_v1"}}
    assert reference_mode(legacy)=="frontier_centroid_v1"
    assert not require_reference_compatibility(legacy,{"mapping":{"reference_mode":"frontier_centroid_v1"}})
    with pytest.raises(ValueError,match="reference mode differs"):
        require_reference_compatibility(legacy,current)
    assert require_reference_compatibility(legacy,current,allow_transfer=True)
    with pytest.raises(ValueError,match="unknown velocity reference"):
        reference_mode({"mapping":{"reference_mode":"typo"}})


def test_region_bearing_is_a_static_task_cue_independent_of_frontier_geometry():
    mapper=make_mapper()
    scheduler=ResponsibilityScheduler(2,agents=2,region_centers_xy=mapper.region_centers_xy,device="cpu")
    builder=VelocityObservationBuilder(mapper,scheduler,reference_mode="region_bearing_v1")
    frontier=torch.zeros_like(mapper.state,dtype=torch.bool)
    first=builder._reference_points(frontier)
    frontier[:,0,0,0]=True
    frontier[1,-1,-1,-1]=True
    torch.testing.assert_close(builder._reference_points(frontier),first,rtol=0,atol=0)
    torch.testing.assert_close(first,mapper.region_centers_xy[None].expand(2,-1,-1),rtol=0,atol=0)
    first.zero_()
    assert builder._reference_points(frontier).abs().sum()>0


def test_explicit_legacy_reference_matches_existing_observation_tensors():
    mapper=make_mapper()
    scheduler=ResponsibilityScheduler(2,agents=2,region_centers_xy=mapper.region_centers_xy,device="cpu")
    default=VelocityObservationBuilder(mapper,scheduler,local_shape_zyx=(4,6,6))
    legacy=VelocityObservationBuilder(mapper,scheduler,local_shape_zyx=(4,6,6),reference_mode="frontier_centroid_v1")
    state=torch.zeros(2,2,13);state[...,3]=1;state[...,2]=1
    depth=torch.ones(2,2,4,4,4);actions=torch.zeros(2,2,4);steps=torch.zeros(2)
    a=default.build(state,depth,actions,steps);b=legacy.build(state,depth,actions,steps)
    for key in a[0]:torch.testing.assert_close(a[0][key],b[0][key],rtol=0,atol=0)
    for key in a[1]:torch.testing.assert_close(a[1][key],b[1][key],rtol=0,atol=0)


def test_checkpoint_transfer_is_explicit_and_retains_trained_weights_and_optimizer(tmp_path):
    from copy import deepcopy
    from test_velocity_exploration_v1 import THREE_AGENT_CONFIG
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer

    cfg = load_velocity_exploration_config(THREE_AGENT_CONFIG)
    cfg['training'].update(device='cpu', output_dir=str(tmp_path / 'source'))
    source = VelocityMAPPOTrainer(cfg, object())
    # Materialize Adam's momentum state; merely testing an empty optimizer would
    # not verify the continuation needed by the paired native experiment.
    first = next(source.actor.parameters())
    first.sum().backward()
    source.optimizer.step()
    source.update_index, source.agent_transitions = 20, 737280
    checkpoint = source.save('source.pt')
    target_cfg = deepcopy(cfg)
    target_cfg['mapping']['reference_mode'] = 'region_bearing_v1'
    target_cfg['training']['output_dir'] = str(tmp_path / 'target')
    target = VelocityMAPPOTrainer(target_cfg, object())
    before = next(target.actor.parameters()).clone()
    with pytest.raises(ValueError, match='reference mode differs'):
        target.load(checkpoint)
    torch.testing.assert_close(next(target.actor.parameters()), before, rtol=0, atol=0)
    target.load(checkpoint, allow_reference_transfer=True)
    assert (target.update_index, target.agent_transitions) == (20, 737280)
    for expected, actual in zip(source.actor.parameters(), target.actor.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for expected, actual in zip(source.critic.parameters(), target.critic.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected = next(iter(source.optimizer.state.values()))
    actual = next(iter(target.optimizer.state.values()))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
