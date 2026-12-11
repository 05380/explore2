import copy
from pathlib import Path

import pytest
import yaml

from racer_rmappo.vector_training_distribution import resolve_vector_training_distribution, VERSION


CONFIGS = Path(__file__).parents[2] / 'configs'


def inputs():
    cfg = yaml.safe_load((CONFIGS / 'exploration_v5_task_completion_isaac.yaml').read_text())
    task = yaml.safe_load((CONFIGS / 'exploration_v5_task_completion_diverse.yaml').read_text())
    cfg['scene']['spawn_position_m'] = task['scene_override']['spawn_position_m']
    cfg['scene']['obstacles'] = copy.deepcopy(task['scene_override']['obstacles'])
    return cfg, task


def test_four_world_distribution_is_reproducible_distinct_and_statically_safe():
    cfg, task = inputs()
    runtime, worlds, evidence = resolve_vector_training_distribution(cfg, task, 4)
    again = resolve_vector_training_distribution(cfg, task, 4)
    assert evidence == again[2] and evidence['version'] == VERSION and evidence['passed']
    assert runtime == again[0] and runtime['scene']['obstacles'] == []
    assert runtime['scene']['world_obstacles'][0] == cfg['scene']['obstacles']
    assert [row['layout_seed'] for row in evidence['worlds']] == [17, 41, 73, 97]
    assert [row['region_name'] for row in evidence['worlds']] == ['east_patch', 'north_patch', 'west_patch', 'south_patch']
    assert len({tuple(row['task_ids']) for row in evidence['worlds']}) == 4
    assert len({len(row['task_ids']) for row in evidence['worlds']}) == 1
    assert all(row['static_audit']['passed'] for row in evidence['worlds'])
    assert [world['region_tasks']['training_region_cycle'][0] for world in worlds] == [
        'east_patch', 'north_patch', 'west_patch', 'south_patch']
    assert all(world['scene_override']['obstacles'] == row['obstacles'] for world, row in zip(worlds, evidence['worlds']))


@pytest.mark.parametrize('damage', ['count', 'seed', 'region', 'reward'])
def test_distribution_rejects_ambiguous_or_unbalanced_world_contract(damage):
    cfg, task = inputs()
    if damage == 'count':
        with pytest.raises(ValueError, match='one declared seed and region'):
            resolve_vector_training_distribution(cfg, task, 2)
        return
    if damage == 'seed':task['vector_training_distribution']['layout_seeds'][1] = 17
    elif damage == 'region':task['vector_training_distribution']['region_cycle'][1] = 'east_patch'
    else:task['region_tasks']['regions']['north_patch']['upper'][0] = 5.
    with pytest.raises(ValueError):resolve_vector_training_distribution(cfg, task, 4)
