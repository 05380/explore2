"""Outdoor scene contracts: no invented free prior, controlled removal and pairing."""
import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from racer_rmappo.outdoor_curriculum import build_cases,outdoor_layout,validate_scene,aabb,box_gap

ROOT=Path(__file__).parents[2]

def inputs():
    return tuple(yaml.safe_load((ROOT/'configs'/p).read_text()) for p in ['exploration_v3_c1b_outward_potential.yaml','isaac_single.yaml'])


def test_removing_ceiling_changes_no_task_sensor_reward_or_planner_contract():
    task,cfg=inputs();before=copy.deepcopy((task,cfg));cases=build_cases(task,cfg)
    assert (task,cfg)==before
    variant=cases[0]['task'];old=copy.deepcopy(task)
    old['scene_override']['obstacles']=[o for o in old['scene_override']['obstacles'] if o['name']!='room_ceiling']
    assert variant==old
    assert cases[0]['config']['camera']==cfg['camera']
    assert cases[0]['config']['scene']['flight_bounds_max_m']==cfg['scene']['flight_bounds_max_m']


def test_house_addition_preserves_exact_same_trees_and_all_learning_contracts():
    task,cfg=inputs();_,trees,mixed,heldout=build_cases(task,cfg)
    a=copy.deepcopy(trees['task']);b=copy.deepcopy(mixed['task'])
    b['scene_override']['obstacles']=[o for o in b['scene_override']['obstacles'] if o['name']!='outdoor_house_0']
    assert a==b
    assert len(mixed['task']['scene_override']['obstacles'])==9
    assert mixed['config']['camera']==trees['config']['camera']==cfg['camera']
    assert mixed['layout']['seed']!=heldout['layout']['seed'] and heldout['layout']['heldout']
    for c in (trees,mixed,heldout):
        assert c['static_checks']['passed']
        assert not any('room' in o['name'] for o in c['task']['scene_override']['obstacles'])
        assert c['task']['map']==task['map']


@pytest.mark.parametrize('seed',range(20))
def test_seeded_sparse_layout_keeps_prior_free_and_physical_passage_margins(seed):
    task,cfg=inputs();layout=outdoor_layout(seed)
    assert layout==outdoor_layout(seed)
    task['scene_override']['obstacles']=layout['trees']+[layout['house']]
    assert validate_scene(task,cfg)['passed']
    crowns=[o for o in layout['trees'] if o['name'].endswith('crown')]+[layout['house']]
    for i,one in enumerate(crowns):
        lo,hi=aabb(one)
        assert np.all(lo[:2]>=-10) and np.all(hi[:2]<=10)
        for two in crowns[i+1:]:
            a,b=aabb(two)
            assert box_gap(lo[:2],hi[:2],a[:2],b[:2])>=3.1


def test_validator_rejects_obstacle_in_surveyed_launch_prior_even_without_spawn_collision():
    task,cfg=inputs();task['scene_override']['obstacles']=[dict(name='bad_crown',shape='sphere',position_m=[3.,3.,3.],size_m=[2.,2.,2.])]
    result=validate_scene(task,cfg)
    assert not result['passed'] and result['launch_prior_overlaps']==['bad_crown']


def test_layout_and_heldout_contract_validation():
    task,cfg=inputs()
    with pytest.raises(ValueError,match='heldout'):build_cases(task,cfg,17,17)
    with pytest.raises(ValueError):outdoor_layout(-1)
    with pytest.raises(ValueError):outdoor_layout(2,100)
