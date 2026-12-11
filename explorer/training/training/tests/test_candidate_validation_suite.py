import copy,importlib.util
from pathlib import Path
import pytest,yaml
SCRIPT=Path(__file__).resolve().parents[1]/'scripts/candidate_validation_suite.py'
spec=importlib.util.spec_from_file_location('validation_suite',SCRIPT);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
ROOT=SCRIPT.parents[2]
SUITE=yaml.safe_load((ROOT/'experiments/c1_validation/suite.yaml').read_text())
BASE=yaml.safe_load((ROOT/'configs/exploration_v3_c1_local_move.yaml').read_text())


@pytest.mark.parametrize('case',SUITE['cases'],ids=lambda c:c['id'])
def test_variations_preserve_policy_sensor_reward_and_prior(case):
    original=copy.deepcopy(BASE);task=module.make_task(BASE,case,mode='categorical',seed=23)
    assert BASE==original
    for k in set(BASE)-{'scene_override','comparison'}:assert task[k]==BASE[k]
    assert task['scene_override']['spawn_position_m']==case['spawn_position_m']
    assert task['comparison']['network_action_mode']=='categorical'


def test_invalid_prior_and_spawn_rejected():
    case=copy.deepcopy(SUITE['cases'][0]);case['room_half_size_xy_m']=[2.,4.]
    with pytest.raises(ValueError,match='intersects'):module.make_task(BASE,case,mode='greedy',seed=23)
    case=copy.deepcopy(SUITE['cases'][0]);case['spawn_position_m']=[3.,0.,2.5]
    with pytest.raises(ValueError,match='inside'):module.make_task(BASE,case,mode='greedy',seed=23)


def good():
    return dict(new_sensor_voxels=300,first_certified_connected_cells=5,distinct_new_cells_with_completed_observation=2,
        completed_goals=2,path_length_m=3.,max_excursion_m=1.2,run_minimum_outer_gap_m=1.5,planner_failures=0,safety_overrides=0,terminated=0)


@pytest.mark.parametrize('field,value',[('distinct_new_cells_with_completed_observation',1),('run_minimum_outer_gap_m',.99),('safety_overrides',1),('terminated',1),('planner_failures',1)])
def test_opening_cells_or_high_reward_cannot_hide_failed_execution(field,value):
    s=good();s[field]=value
    assert not module.competence(s,SUITE['case_gate'])['passed']


def test_promotion_requires_same_cases_both_modes_and_integrity():
    case={k:dict(summary=dict(distinct_new_cells_with_completed_observation=0 if k.startswith('before') else 2),competence=dict(passed=True)) for k in ['rule','before_greedy','before_sampled','after_greedy','after_sampled']}
    cases={str(i):copy.deepcopy(case) for i in range(5)};limits=SUITE['promotion_gate']
    assert module.promotion(cases,limits,True)['passed']
    assert not module.promotion(cases,limits,False)['passed']
    cases['0']['after_sampled']['competence']['passed']=False
    cases['1']['after_greedy']['competence']['passed']=False
    assert not module.promotion(cases,limits,True)['passed']
    assert not module.promotion({k:v for k,v in cases.items() if k!='0'},limits,True)['passed']
