"""Deterministic, safety-audited training diversity for cloned Isaac worlds.

This module only prepares declared scene geometry and per-world task configs.
It does not expose scene truth to the policy, map, reward, or planner.
"""
import copy
import numpy as np

from .exploration_mapping import MapSpec
from .outdoor_curriculum import aabb, outdoor_layout
from .region_tasks import TaskGrid


VERSION = 'cardinal_regions_seeded_outdoor_v1'


def _strict_config(value):
    required = {'version', 'allowed_num_envs', 'layout_seeds', 'region_cycle',
                'tree_count', 'include_house'}
    if not isinstance(value, dict) or set(value) != required or value.get('version') != VERSION:
        raise ValueError('unknown vector training distribution')
    if (not isinstance(value['allowed_num_envs'], list)
            or any(type(n) is not int or n < 1 for n in value['allowed_num_envs'])):
        raise ValueError('invalid allowed world counts')
    if (not isinstance(value['layout_seeds'], list)
            or any(type(seed) is not int or seed < 0 for seed in value['layout_seeds'])):
        raise ValueError('invalid layout seeds')
    if (not isinstance(value['region_cycle'], list)
            or any(not isinstance(name, str) or not name for name in value['region_cycle'])):
        raise ValueError('invalid region cycle')
    if type(value['tree_count']) is not int or not 0 <= value['tree_count'] <= 8:
        raise ValueError('invalid tree count')
    if type(value['include_house']) is not bool:
        raise ValueError('include_house must be boolean')
    return value


def _static_world_checks(cfg, task, obstacles, region_name):
    scene = cfg['scene']; mapping = task['map']; region = task['region_tasks']['regions'][region_name]
    spawn = np.asarray(task['scene_override']['spawn_position_m'], dtype=float)
    prior_lo = np.asarray(mapping['surveyed_launch_min_m'], dtype=float)
    prior_hi = np.asarray(mapping['surveyed_launch_max_m'], dtype=float)
    bounds_lo = np.asarray(scene['flight_bounds_min_m'], dtype=float)
    bounds_hi = np.asarray(scene['flight_bounds_max_m'], dtype=float)
    names = [item['name'] for item in obstacles]
    overlap = []
    within_xy = True
    geometry_valid = True
    for item in obstacles:
        try:
            lo, hi = aabb(item)
            geometry_valid &= bool(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo < hi))
            overlap.extend([item['name']] if np.all(lo < prior_hi) and np.all(hi > prior_lo) else [])
            within_xy &= bool(np.all(lo[:2] >= bounds_lo[:2]) and np.all(hi[:2] <= bounds_hi[:2]))
        except (KeyError, TypeError, ValueError):
            geometry_valid = False; within_xy = False
    checks = dict(
        unique_primitive_names=len(names) == len(set(names)),
        finite_positive_geometry=bool(geometry_valid),
        launch_prior_clear=not overlap,
        obstacle_footprints_within_xy_bounds=bool(within_xy),
        spawn_strictly_inside_launch_prior=bool(np.all(spawn > prior_lo) and np.all(spawn < prior_hi)),
        region_declared=region_name in task['region_tasks']['regions'],
        camera_uses_real_ten_meter_depth=(cfg['camera']['min_depth_m'] == .2 and cfg['camera']['max_depth_m'] == 10.),
        no_synthetic_depth=task['sensor']['kind'] == 'distance_to_image_plane')
    return dict(passed=all(checks.values()), checks=checks, launch_prior_overlaps=overlap,
                region_name=region_name, region=copy.deepcopy(region), primitive_count=len(obstacles))


def resolve_vector_training_distribution(cfg, task, num_envs):
    """Return runtime config, independent per-world tasks, and exact evidence.

    Without ``vector_training_distribution`` this preserves the historical
    identical-world behavior.  The diversity protocol requires an exact world
    count so a resume cannot silently repeat seeds or responsibilities.
    """
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError('positive num_envs required')
    declared = task.get('vector_training_distribution')
    if declared is None:
        worlds = [copy.deepcopy(task) for _ in range(num_envs)]
        evidence = dict(version='identical_worlds_v1', passed=True, num_envs=num_envs,
            worlds=[dict(env_id=f'env_{i}', region_name=task['region_tasks']['training_region_cycle'][0],
                obstacles=copy.deepcopy(cfg['scene']['obstacles'])) for i in range(num_envs)])
        return copy.deepcopy(cfg), worlds, evidence
    declared = _strict_config(declared)
    seeds = declared['layout_seeds']; regions = declared['region_cycle']
    if num_envs not in declared['allowed_num_envs'] or len(seeds) != num_envs or len(regions) != num_envs:
        raise ValueError('distribution requires one declared seed and region per world')
    if len(set(seeds)) != num_envs or len(set(regions)) != num_envs:
        raise ValueError('training worlds require distinct layout seeds and regions')
    configured_cycle = task['region_tasks']['training_region_cycle']
    if configured_cycle != regions:
        raise ValueError('region cycle must exactly match the per-world distribution')
    mc = task['map']; spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
    grid = TaskGrid(spec, task['region_tasks']['grid_shape'])
    world_records = []; world_tasks = []; world_obstacles = []
    task_counts = []
    for i, (seed, region_name) in enumerate(zip(seeds, regions)):
        if region_name not in task['region_tasks']['regions']:
            raise ValueError('distribution references an undeclared region')
        region = task['region_tasks']['regions'][region_name]
        task_ids = grid.ids_in_box(region['lower'], region['upper']); task_counts.append(len(task_ids))
        layout = outdoor_layout(seed, declared['tree_count'])
        obstacles = copy.deepcopy(layout['trees'] + ([layout['house']] if declared['include_house'] else []))
        checks = _static_world_checks(cfg, task, obstacles, region_name)
        if not checks['passed']:
            raise ValueError(f'unsafe vector world {i}: {checks}')
        per_task = copy.deepcopy(task)
        per_task['region_tasks']['training_region_cycle'] = [region_name]
        per_task['region_tasks']['evaluation_region'] = region_name
        per_task['scene_override']['obstacles'] = copy.deepcopy(obstacles)
        per_task['vector_training_distribution']['active_world'] = dict(env_id=f'env_{i}', layout_seed=seed,
            region_name=region_name)
        world_tasks.append(per_task); world_obstacles.append(obstacles)
        world_records.append(dict(env_id=f'env_{i}', layout_seed=seed, region_name=region_name,
            task_ids=list(task_ids), obstacles=copy.deepcopy(obstacles), static_audit=checks,
            generator_clearance_m=layout['minimum_between_object_aabb_gap_m']))
    if len(set(task_counts)) != 1:
        raise ValueError('parallel responsibilities must contain equal task-block counts')
    runtime = copy.deepcopy(cfg)
    runtime['scene']['obstacles'] = []
    runtime['scene']['world_obstacles'] = copy.deepcopy(world_obstacles)
    evidence = dict(version=VERSION, passed=True, num_envs=num_envs,
        policy_inputs_exclude_scene_truth=True, reward_unchanged=True,
        distinct_layout_seeds=True, distinct_regions=True, equal_task_block_counts=True,
        declared=copy.deepcopy(declared), worlds=world_records)
    return runtime, world_tasks, evidence
