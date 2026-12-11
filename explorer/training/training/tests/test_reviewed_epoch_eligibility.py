import copy
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('reviewed_epoch',Path(__file__).parents[1]/'scripts/resume_residual_epoch_pilot.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


def evidence():
    return [dict(case=f'seed{s}_{v}',passed=not(s==41 and v=='baseline'),evidence_valid=True,
        reviewed_planning_failure=s==41 and v=='baseline',complete=v=='residual',
        decisions=83 if s==17 else 120,classified_cells=500 if v=='residual' else 499,
        initial_observation_sha256=str(s)) for s,v in ((17,'residual'),(41,'baseline'),(41,'residual'),(73,'baseline'),(73,'residual'))]


def test_valid_control_failure_does_not_become_success():
    rows=evidence();before=copy.deepcopy(rows)
    assert driver.eligibility(rows)['passed']
    assert rows==before and not rows[1]['passed']


@pytest.mark.parametrize('issue',('missing','duplicate','integrity','unknown_failure','new_failure','no_success','lost_success','fewer_cells','initial','reproduction'))
def test_reject_unverified_or_unsafe_candidate_trial(issue):
    rows=evidence()
    if issue=='missing':rows.pop()
    elif issue=='duplicate':rows.append(copy.deepcopy(rows[0]))
    elif issue=='integrity':rows[1]['evidence_valid']=False
    elif issue=='unknown_failure':rows[1]['reviewed_planning_failure']=False
    elif issue=='new_failure':rows[2]['passed']=False;rows[2]['reviewed_planning_failure']=True
    elif issue=='no_success':rows[2]['complete']=rows[4]['complete']=False
    elif issue=='lost_success':rows[3]['complete']=True;rows[4]['complete']=False
    elif issue=='fewer_cells':rows[2]['complete']=False;rows[2]['classified_cells']=490
    elif issue=='initial':rows[2]['initial_observation_sha256']='wrong'
    elif issue=='reproduction':rows[0]['decisions']=84
    assert not driver.eligibility(rows)['passed']
