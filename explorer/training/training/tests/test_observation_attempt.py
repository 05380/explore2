from dataclasses import replace
from types import SimpleNamespace
import pytest
from racer_rmappo.exploration_mapping import FusionResult
from racer_rmappo.observation_attempt import ObservationAttempt
from racer_rmappo.candidate_env import CandidateEnv

EMPTY = FusionResult(True, 'fused', 1, 0, 0, 0, 0)


def test_blank_frames_release_settled_target_without_success():
    attempt = ObservationAttempt()
    for time in (0., .2, .4, .6, .8):
        assert attempt.update(True, EMPTY, time) is None
    assert attempt.update(True, EMPTY, 1.) == 'NO_VALID_DEPTH'


def test_transient_dropout_can_recover_with_a_real_map_update():
    attempt = ObservationAttempt()
    assert attempt.update(True, EMPTY, 0.) is None
    frame = replace(EMPTY, valid_rays=1, free_updates=2)
    assert attempt.update(True, frame, .2) == 'OBSERVED'


def test_stale_and_repeated_frames_do_not_finish_an_attempt():
    attempt = ObservationAttempt()
    assert attempt.update(True, EMPTY, 0.) is None
    for _ in range(5):
        assert attempt.update(True, EMPTY, 0.) is None
    assert attempt.update(True, replace(EMPTY, accepted=False), 5.) is None
    assert attempt.update(True, EMPTY, 5.2) is None
    assert attempt.update(True, EMPTY, 5.4) == 'NO_VALID_DEPTH'


def test_unsettled_frames_reset_dwell_and_new_goal_cannot_inherit_wait():
    attempt = ObservationAttempt()
    attempt.update(True, EMPTY, 0.)
    attempt.update(True, EMPTY, .8)
    assert attempt.update(False, EMPTY, 1.) is None
    assert attempt.update(True, EMPTY, 1.2) is None
    attempt.reset()
    assert attempt.update(True, EMPTY, 2.4) is None
    assert attempt.update(True, EMPTY, 2.6) is None


def test_valid_rays_outside_map_are_not_counted_as_success():
    attempt = ObservationAttempt()
    no_updates = replace(EMPTY, valid_rays=2)
    attempt.update(True, no_updates, 0.)
    attempt.update(True, no_updates, .5)
    assert attempt.update(True, no_updates, 1.) == 'NO_MAP_UPDATE'


def test_candidate_release_keeps_failure_status_and_disables_active_target():
    env = CandidateEnv.__new__(CandidateEnv)
    env.probe = SimpleNamespace(timing=SimpleNamespace(physics_time_s=2.))
    env.observation_attempt = ObservationAttempt()
    env.active = SimpleNamespace(position_m=(0., 0., 2.), yaw_rad=0.)
    env.history = []
    env.goal_index = 0
    env.report = {'goals': [dict(completed=False, status='EXECUTING')]}
    env._finish_active('NO_VALID_DEPTH')
    assert env.active is None and env.goal_index is None
    assert env.report['goals'][0]['completed'] is False
    assert env.report['goals'][0]['status'] == 'NO_VALID_DEPTH'
    assert len(env.history) == 1


@pytest.mark.parametrize('dwell', [0., -1., float('nan')])
def test_invalid_dwell_is_rejected(dwell):
    with pytest.raises(ValueError):
        ObservationAttempt(dwell)
