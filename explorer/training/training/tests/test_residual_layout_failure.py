"""Only verified planning termination may allow collecting other diagnostics."""
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('layout_review',Path(__file__).parents[1]/'scripts/complete_residual_layout_review.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


def evidence():
    report=dict(passed=False,checks=dict(no_safety_abort=False,full_budget=False,no_collision_or_oob=True,
        obstacle_gap=True,timing=True,tracking_within_margin=True),transitions=[dict(failure='NO_SAFE_BRAKE',
        terminated=True,truncated=False,successful=False,end_time_s=82.,reward_components=dict(terminal_failure=-10.))],
        plans=[dict(kind='BRAKE',trajectory=None,rejected_at_time_s=82.,certificate=dict(passed=False))])
    checks={k:True for k in ('depth','feedback','reward','task_navigation','task_completion','sources_exact',
        'no_teacher_at_evaluation','actions_exact_seeded_replay','probabilities_exact','action_mask_and_transition_match',
        'checkpoint_exact','loaded_parameters_unchanged')}
    checks.update(native=False,progress=False)
    return report,dict(passed=False,checks=checks),dict(exit_code=2,native_shutdown_returned=True),dict(failures=['native_integrity_and_safety'])


def test_verified_failure_stays_failed():
    r,g,e,p=evidence()
    assert driver.reviewed_planning_failure(r,g,e,p)
    assert not r['passed'] and not g['passed']


@pytest.mark.parametrize('reason',('collision','clearance','crash','shutdown','depth','missing_depth','other_progress',
                                   'missing_brake','wrong_end','successful','wrong_penalty','exception'))
def test_unreviewed_failure_stops_diagnostic_queue(reason):
    r,g,e,p=evidence()
    if reason=='collision':r['checks']['no_collision_or_oob']=False
    elif reason=='clearance':r['checks']['obstacle_gap']=False
    elif reason=='crash':e['exit_code']=1
    elif reason=='shutdown':e['native_shutdown_returned']=False
    elif reason=='depth':g['checks']['depth']=False
    elif reason=='missing_depth':del g['checks']['depth']
    elif reason=='other_progress':p['failures'].append('final_graph')
    elif reason=='missing_brake':r['plans']=[]
    elif reason=='wrong_end':r['plans'][0]['rejected_at_time_s']=81.
    elif reason=='successful':r['transitions'][0]['successful']=True
    elif reason=='wrong_penalty':r['transitions'][0]['reward_components']['terminal_failure']=0.
    elif reason=='exception':r['exception']='unexpected runtime error'
    assert not driver.reviewed_planning_failure(r,g,e,p)
