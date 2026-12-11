"""The learning pilot must not start when residual-candidate validation fails."""
import copy
import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('residual_review',Path(__file__).parents[1]/'scripts/run_residual_epoch_review.py')
driver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def evidence():
    rows=[]
    for seed,variant in ((17,'residual'),(41,'baseline'),(41,'residual'),(73,'baseline'),(73,'residual')):
        complete=variant=='residual'
        rows.append(dict(case=f'seed{seed}_{variant}',passed=True,complete=complete,
            decisions=83 if seed==17 else 120,classified_cells=500 if complete else 499,
            initial_observation_sha256=f'initial-{seed}'))
    return rows


def test_valid_native_pairs_enable_bounded_learning():
    rows=evidence();original=copy.deepcopy(rows)
    assert driver.validation_gate(rows)['passed']
    assert rows==original


@pytest.mark.parametrize('failure',('missing','duplicate','audit','reproduction','initial','empty_initial',
                                   'lost_success','no_heldout_success','lower_total'))
def test_bad_validation_never_starts_learning(failure):
    rows=evidence()
    if failure=='missing':rows.pop()
    elif failure=='duplicate':rows.append(copy.deepcopy(rows[-1]))
    elif failure=='audit':rows[-1]['passed']=False
    elif failure=='reproduction':rows[0]['decisions']=84
    elif failure=='initial':rows[2]['initial_observation_sha256']='different'
    elif failure=='empty_initial':
        rows[1]['initial_observation_sha256']=rows[2]['initial_observation_sha256']=''
    elif failure=='lost_success':
        rows[1]['complete']=True;rows[2]['complete']=False
    elif failure=='no_heldout_success':
        rows[2]['complete']=rows[4]['complete']=False
    elif failure=='lower_total':
        rows[2]['complete']=False;rows[2]['classified_cells']=490
    assert not driver.validation_gate(rows)['passed']
