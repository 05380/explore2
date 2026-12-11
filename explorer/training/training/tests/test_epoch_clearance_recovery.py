from copy import deepcopy
import pytest
from audit_epoch_clearance_recovery import original_failures_are_only_gap


def evidence():
    root = dict(passed=False,completed_samples=3072,updates=[{}]*4,checks=dict(native_safety_env_3=False,checkpoint_step_count=True))
    audit = dict(passed=False,total_samples=3072,native_ppo_updates=4,
        checks=dict(runtime_passed=False,clean_native_exit=False,env_3_samples_and_rewards=False,control_barrier_evidence=False,runtime_sources_exact=True),
        control_barrier_audit=dict(checks=dict(world_3_physical_gate_preserved=False,world_3_durations_from_real_ticks=True)))
    worlds = [dict(training_checks=dict(obstacle_gap=i!=3,no_collision_or_oob=True,actual_speed=True)) for i in range(4)]
    samples = [dict(checks=dict(native_report_passed=i!=3,independent_reward_reconstruction=True)) for i in range(4)]
    return [root,audit,worlds,samples,dict(exit_code=2,native_shutdown_returned=True)]


def test_only_recorded_box_gap_failure_is_eligible_for_supplement():
    assert original_failures_are_only_gap(*evidence())


@pytest.mark.parametrize('problem', ['collision','speed','reward','source','duration','crash','partial','different_world','exception','extra_check'])
def test_other_failures_never_bypassed(problem):
    root,audit,worlds,samples,execution=deepcopy(evidence())
    if problem=='collision':worlds[3]['training_checks']['no_collision_or_oob']=False
    if problem=='speed':worlds[3]['training_checks']['actual_speed']=False
    if problem=='reward':samples[3]['checks']['independent_reward_reconstruction']=False
    if problem=='source':audit['checks']['runtime_sources_exact']=False
    if problem=='duration':audit['control_barrier_audit']['checks']['world_3_durations_from_real_ticks']=False
    if problem=='crash':execution['native_shutdown_returned']=False
    if problem=='partial':root['completed_samples']=2304
    if problem=='different_world':worlds[0]['training_checks']['obstacle_gap']=False
    if problem=='exception':root['exception']='some error'
    if problem=='extra_check':root['checks']['checkpoint_step_count']=False
    assert not original_failures_are_only_gap(root,audit,worlds,samples,execution)
