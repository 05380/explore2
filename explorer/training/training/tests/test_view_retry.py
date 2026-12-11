from dataclasses import replace
import math
from types import MappingProxyType
import numpy as np
import pytest
from test_execution_feedback import feedback_observation, measured_record
from racer_rmappo.view_retry import ViewRetryCooldown


def failure(**kwargs):
    result = measured_record('NO_VALID_DEPTH')
    result.update(settled_frames=6, settled_valid_rays=0)
    result.update(kwargs)
    return result


def zero_progress(**kwargs):
    result = failure(outcome='OBSERVED', settled_frames=2, settled_valid_rays=40,
        new_sensor_voxels=0, newly_connected_cells=0)
    result.update(kwargs)
    return result


def task_view_observation(*, predicted_gain=0., time_s=10.):
    base = feedback_observation(); poses = list(base.batch.slots)
    poses[0] = replace(poses[0], source='task_view')
    candidates = base.tensors['candidates'].copy(); candidates[0, 17] = predicted_gain
    candidates.setflags(write=False)
    return replace(base, time_s=time_s, batch=replace(base.batch, slots=tuple(poses)),
        tensors=MappingProxyType(dict(base.tensors, candidates=candidates)))


def test_failed_pose_unavailable_without_changing_safety_geometry_or_actor_tokens():
    base = feedback_observation()
    result, audit = ViewRetryCooldown().apply(base, [failure()])
    assert audit['blocked'][0]['index'] == 0
    assert not result.tensors['action_mask'][0] and base.tensors['action_mask'][0]
    assert result.batch is base.batch
    for key in base.tensors:
        if key != 'action_mask':
            assert result.tensors[key] is base.tensors[key]
    np.testing.assert_array_equal(result.tensors['action_mask'][1:], base.tensors['action_mask'][1:])
    with pytest.raises(ValueError, match='masked'):result.resolve(0, result.batch.batch_id)
    with pytest.raises(ValueError):result.tensors['action_mask'][0] = True


def test_cooldown_expires_and_fresh_episode_has_no_failure_memory():
    base = feedback_observation(); rule = ViewRetryCooldown()
    assert not rule.apply(replace(base, time_s=29.999), [failure()])[0].tensors['action_mask'][0]
    assert rule.apply(replace(base, time_s=30.), [failure()])[0].tensors['action_mask'][0]
    fresh = replace(base, batch=replace(base.batch, episode_id='fresh'))
    np.testing.assert_array_equal(rule.apply(fresh, [])[0].tensors['action_mask'], base.tensors['action_mask'])
    with pytest.raises(ValueError, match='cross-episode'):rule.apply(fresh, [failure()])


@pytest.mark.parametrize('record', [failure(outcome='OBSERVED'), failure(outcome='WAIT'),
    failure(outcome='SWITCHED'), failure(settled_frames=2), failure(settled_valid_rays=1)])
def test_success_interruption_and_unconfirmed_depth_failures_remain_available(record):
    base = feedback_observation()
    np.testing.assert_array_equal(ViewRetryCooldown().apply(base, [record])[0].tensors['action_mask'], base.tensors['action_mask'])


def test_successful_later_observation_supersedes_failure_and_ids_do_not_bypass_cooldown():
    base = feedback_observation(); rule = ViewRetryCooldown()
    success = failure(outcome='OBSERVED', time_s=1.)
    later = replace(base, time_s=2.)
    assert rule.apply(later, [failure(), success])[0].tensors['action_mask'][0]
    poses = list(base.batch.slots); poses[0] = replace(poses[0], candidate_id='new_id', yaw_rad=2*math.pi)
    changed = replace(base, batch=replace(base.batch, slots=tuple(poses)))
    assert not rule.apply(changed, [failure()])[0].tensors['action_mask'][0]


def test_different_view_remains_available_and_no_previously_masked_action_is_enabled():
    base = feedback_observation(); rule = ViewRetryCooldown()
    poses = list(base.batch.slots); poses[1] = replace(poses[0], candidate_id='new_heading', yaw_rad=.3)
    poses[2] = replace(poses[0], candidate_id='new_position', position_m=(.8, 0, 2.5))
    base = replace(base, batch=replace(base.batch, slots=tuple(poses)))
    mask = base.tensors['action_mask'].copy(); mask[3] = False
    base = replace(base, tensors=MappingProxyType(dict(base.tensors, action_mask=mask)))
    result, _ = rule.apply(base, [failure()])
    assert result.tensors['action_mask'][1:3].all() and not result.tensors['action_mask'][3]
    assert not np.any(result.tensors['action_mask'] & ~mask)
    np.testing.assert_array_equal(result.tensors['action_mask'][-2:], mask[-2:])


def test_all_failed_poses_preserve_wait_and_config_is_explicit():
    base = feedback_observation()
    records = [failure(position_m=p.position_m, yaw_rad=p.yaw_rad) for p in base.batch.slots if p is not None]
    result, _ = ViewRetryCooldown().apply(base, records)
    assert not result.tensors['action_mask'][:-2].any()
    assert result.resolve(65, result.batch.batch_id) == 'WAIT'
    assert ViewRetryCooldown.from_config(None) is None
    for config in [dict(version='typo'), dict(cooldown_s=0), dict(cooldown_s=True),
                   dict(position_radius_m=float('nan')), dict(yaw_radius_rad=1.),
                   dict(repeat_count=1), dict(lookback_s=0)]:
        with pytest.raises(ValueError):ViewRetryCooldown.from_config(config)
    for record in [failure(time_s=1.), failure(map_revision=2)]:
        with pytest.raises(ValueError, match='noncausal'):ViewRetryCooldown().apply(base, [record])


def test_repeated_zero_progress_task_view_is_temporarily_masked_after_arrival():
    base = task_view_observation()
    rule = ViewRetryCooldown(version='repeated_zero_progress_cooldown_v2')
    records = [zero_progress(time_s=2.), zero_progress(time_s=4.)]
    result, audit = rule.apply(base, records, arrived_at_task=True, task_completion_fraction=.998)
    assert not result.tensors['action_mask'][0]
    assert audit['blocked'] == [dict(index=0, candidate_id=base.batch.slots[0].candidate_id,
        record_indices=[0, 1], outcome='REPEATED_ZERO_PROGRESS', retry_after_time_s=34.)]
    assert audit['context'] == dict(arrived_at_task=True, task_completion_fraction=.998)
    np.testing.assert_array_equal(result.tensors['action_mask'][1:], base.tensors['action_mask'][1:])


@pytest.mark.parametrize('case', ['not_arrived', 'complete', 'one_record', 'predicted_gain',
    'ordinary_view', 'new_voxel', 'new_connection', 'unsettled', 'expired'])
def test_zero_progress_cooldown_requires_all_observed_task_conditions(case):
    base = task_view_observation(predicted_gain=1. if case == 'predicted_gain' else 0.,
        time_s=40. if case == 'expired' else 10.)
    if case == 'ordinary_view':
        poses = list(base.batch.slots); poses[0] = replace(poses[0], source='frontier')
        base = replace(base, batch=replace(base.batch, slots=tuple(poses)))
    records = [zero_progress(time_s=2.), zero_progress(time_s=4.)]
    if case == 'one_record': records = records[:1]
    if case == 'new_voxel': records[-1]['new_sensor_voxels'] = 1
    if case == 'new_connection': records[-1]['newly_connected_cells'] = 1
    if case == 'unsettled': records[-1]['settled_frames'] = 0
    result, _ = ViewRetryCooldown(version='repeated_zero_progress_cooldown_v2').apply(base, records,
        arrived_at_task=case != 'not_arrived', task_completion_fraction=1. if case == 'complete' else .998)
    assert result.tensors['action_mask'][0]


def test_zero_progress_context_is_validated_and_v1_does_not_add_repeated_masking():
    base = task_view_observation(); records = [zero_progress(time_s=2.), zero_progress(time_s=4.)]
    assert ViewRetryCooldown().apply(base, records, arrived_at_task=True,
        task_completion_fraction=.998)[0].tensors['action_mask'][0]
    rule = ViewRetryCooldown(version='repeated_zero_progress_cooldown_v2')
    for context in [dict(arrived_at_task=1), dict(task_completion_fraction=True),
                    dict(task_completion_fraction=-.1), dict(task_completion_fraction=float('nan'))]:
        with pytest.raises(ValueError):rule.apply(base, records, **context)


def test_independent_auditor_detects_reenabled_failed_action_and_extra_masking(tmp_path):
    import importlib.util
    import json
    from dataclasses import asdict
    from pathlib import Path
    path = Path(__file__).parents[1]/'scripts/audit_view_retry.py'
    spec = importlib.util.spec_from_file_location('retry_auditor', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    base = feedback_observation(); record = failure()
    guarded, log = ViewRetryCooldown().apply(base, [record])
    report = dict(task_config=dict(view_retry=asdict(ViewRetryCooldown()), candidate_ppo=dict(min_goal_commit_s=12.)),
        execution_feedback=[record], feedback_observations=[dict(batch_id=base.batch.batch_id,
            time_s=0., completed_feedback_records=1, active=None, view_retry=log)],
        decisions=[dict(batch=asdict(base.batch), action_mask=guarded.tensors['action_mask'].tolist())])
    (tmp_path/'report.json').write_text(json.dumps(report))
    data=dict(batch_id=np.array([base.batch.batch_id]), ego=base.tensors['ego'][None],
        action_mask=guarded.tensors['action_mask'][None].copy(), action=np.array([1]))
    np.savez_compressed(tmp_path/'comparison_observations.npz', **data)
    assert module.audit(tmp_path)['passed']
    for slot in (0, 2, 65):
        corrupted=dict(data, action_mask=data['action_mask'].copy())
        corrupted['action_mask'][0, slot] = ~corrupted['action_mask'][0, slot]
        np.savez_compressed(tmp_path/'comparison_observations.npz', **corrupted)
        result=module.audit(tmp_path)
        assert not result['passed'] and not result['checks']['cooldown_mask']
