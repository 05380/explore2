#!/usr/bin/env python3
"""Audit episode-local opening and physical entry of new routing cells.

This is offline evaluation over real captured maps. It supplies no policy input,
reward, target or scene truth. Passing integrity checks is not task completion.
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.exploration_mapping import MapSpec, MapSnapshot, FREE
from racer_rmappo.exploration_planning import clearance_mask, clearance_offsets, _reachable
from racer_rmappo.native_trajectory import VehicleLimits


def audit(directory):
    report = json.loads((directory / 'report.json').read_text())
    task = report['task_config']
    mc, pc = task['map'], task['planning']
    spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
    clearance = VehicleLimits.from_config(report['vehicle']).obstacle_center_distance + pc['tracking_margin_m']
    bounds = (report['config']['scene']['flight_bounds_min_m'], report['config']['scene']['flight_bounds_max_m'])
    recovery=pc.get('continuous_start_recovery',False)
    routing_kwargs=dict(start_clearance_m=clearance if recovery else None,bounds=bounds)
    offsets = np.asarray(clearance_offsets(spec.resolution, clearance, pc['clearance_mode']))
    failures, episodes, new_goals = [], [], []

    def check(label, value):
        if not value:
            failures.append(label)

    @lru_cache(maxsize=128)
    def snapshot(sequence):
        frame = next(f for f in report['frames'] if f['stamp']['sequence'] == sequence)
        with np.load(directory / frame['depth_evidence_path']) as data:
            return MapSnapshot(spec, frame['stamp']['episode_id'], int(data['map_revision_after']),
                               float(data['time_s']), data['state_after'], data['sensor_seen_after'], data['trusted_launch'])

    for episode in report['episodes']:
        ep = episode['episode_id']
        frames = [f for f in report['frames'] if f['stamp']['episode_id'] == ep]
        frame_times = [f['stamp']['time_s'] for f in frames]
        initial = snapshot(frames[0]['stamp']['sequence'])
        initial_safe = clearance_mask(initial, clearance, bounds, mode=pc['clearance_mode'])
        initial_reach = set(_reachable(initial, initial_safe, episode['initial_position_m'],**routing_kwargs)[0])
        check(ep + ':initial_graph', initial_reach == set(map(tuple, episode['initial_feedback_connected_indices'])))
        observations = [o for o in report['feedback_observations'] if o['episode_id'] == ep]
        steps = [t for t in report['transitions'] if t['episode_id'] == ep]
        rows = [r for r in report['trace'] if r['episode_id'] == ep]
        goals = [(i, g) for i, g in enumerate(report['goals']) if g['episode_id'] == ep]
        physical = [s for row in rows for s in row['substeps']]
        first_open = next((o['time_s'] - episode['start_time_s'] for o in observations
                           if o['graph']['episode_new_connected_cells'] > 0), None)
        first_new = max([0] + [t['reachability']['episode_new_connected_cells'] for t in steps])
        completed_new = 0
        completed_cells = set()
        for index, goal in goals:
            cell = spec.index(goal['pose']['position_m'])
            if cell in initial_reach:
                continue
            start = goal['start_time_s']
            frame_index = bisect_right(frame_times, start + 1e-8) - 1
            check(f'{ep}:goal{index}:prior_frame_exists', frame_index >= 0)
            if frame_index < 0:
                continue
            frame = frames[frame_index]
            before_goal = snapshot(frame['stamp']['sequence'])
            prior_rows = [r for r in rows if r['time_s'] <= start + 1e-8]
            start_position = prior_rows[-1]['position_m'] if prior_rows else episode['initial_position_m']
            safe = clearance_mask(before_goal, clearance, bounds, mode=pc['clearance_mode'])
            reachable = _reachable(before_goal, safe, start_position,**routing_kwargs)[0]
            plan = next(p for p in report['plans'] if p.get('trajectory') and
                        p['trajectory']['trajectory_id'] == goal['trajectory_id'] and p['episode_id'] == ep)
            decision = next(d for d in report['decisions'] if d['batch']['batch_id'] == goal['batch_id'])
            indices = np.asarray(cell) + offsets
            inside = bool(np.all(indices >= 0) and np.all(indices < spec.shape))
            missing = indices[initial.state[tuple(indices.T)] != FREE] if inside else np.empty((0, 3), dtype=int)
            validation = dict(support_inside_map=inside, same_episode=before_goal.episode_id == ep,
                fresh_map_revision=plan['route']['map_revision'] == before_goal.revision,
                target_currently_safe=bool(safe[cell]), target_currently_reachable=cell in reachable,
                all_initially_nonfree_support_measured=bool(np.all(before_goal.sensor_seen[tuple(missing.T)])),
                all_initially_nonfree_support_now_free=bool(np.all(before_goal.state[tuple(missing.T)] == FREE)),
                trajectory_certified=bool(plan['certificate']['passed']),
                exact_selected_pose=decision['batch']['slots'][decision['selected_index']] == goal['pose'],
                selected_action_valid=bool(decision['action_mask'][decision['selected_index']]),
                no_action_substitution=not decision['heuristic_fallback'])
            for name, value in validation.items():
                check(f'{ep}:goal{index}:{name}', value)
            end = goal.get('end_time_s', steps[-1]['end_time_s'])
            samples = [s for s in physical if start <= s['time_s'] <= end + 1e-7]
            entered = any(spec.index(s['position_m']) == cell for s in samples)
            ended_in_cell = bool(samples and spec.index(samples[-1]['position_m']) == cell)
            observed = goal['completed'] and goal['status'] == 'OBSERVED'
            if observed:
                end_row = min(rows, key=lambda row: abs(row['time_s'] - end))
                end_frame = frames[bisect_right(frame_times, end + 1e-8) - 1]
                yaw_error = abs(math.atan2(math.sin(end_row['yaw_rad'] - goal['pose']['yaw_rad']),
                                           math.cos(end_row['yaw_rad'] - goal['pose']['yaw_rad'])))
                fusion = end_frame['fusion']
                arrival = dict(completion_time_has_telemetry=abs(end_row['time_s'] - end) < 1e-7,
                    completion_after_trajectory=end + 1e-7 >= plan['trajectory']['start_time_s'] + plan['trajectory']['duration_s'],
                    completion_position=math.dist(end_row['position_m'], goal['pose']['position_m']) <= task['execution']['goal_position_tolerance_m'] + 1e-7,
                    completion_heading=yaw_error <= task['execution']['goal_yaw_tolerance_rad'] + 1e-7,
                    completion_speed=end_row['speed_mps'] <= task['execution']['max_arrival_speed_mps'] + 1e-7,
                    completion_upright=end_row['up_z'] >= math.cos(.2) - 1e-7,
                    completion_has_real_observation=abs(end_frame['stamp']['time_s'] - end) < 1e-7 and fusion['accepted'] and fusion['valid_rays'] > 0 and fusion['free_updates'] + fusion['occupied_updates'] > 0)
                validation.update(arrival)
                for name, value in arrival.items():
                    check(f'{ep}:goal{index}:{name}', value)
            milestone = observed and entered and ended_in_cell and all(validation.values())
            completed_new += int(milestone)
            first_completed_visit = milestone and cell not in completed_cells
            if milestone:
                completed_cells.add(cell)
            new_goals.append(dict(episode_id=ep, phase=episode['phase'], goal_index=index,
                position_m=goal['pose']['position_m'], target_cell=list(cell), initially_geometry_safe=bool(initial_safe[cell]),
                initially_nonfree_support_cells=len(missing), start_time_s=start, end_time_s=end,
                map_revision=before_goal.revision, checks=validation, status=goal['status'],
                observed=observed, entered_target_cell=entered, ended_in_target_cell=ended_in_cell,
                verified_new_cell_goal_completed=milestone, first_completed_visit_to_this_new_cell=first_completed_visit))
        last = snapshot(frames[-1]['stamp']['sequence'])
        final_safe = clearance_mask(last, clearance, bounds, mode=pc['clearance_mode'])
        final_reach = set(_reachable(last, final_safe, rows[-1]['position_m'],**routing_kwargs)[0])
        check(ep + ':final_graph', len(final_reach) == steps[-1]['reachability']['current_connected_cells'])
        episodes.append(dict(episode_id=ep, phase=episode['phase'], decisions=len(steps),
            initial_connected_cells=len(initial_reach), final_connected_cells=len(final_reach),
            first_certified_connected_cells=first_new, first_open_elapsed_s=first_open,
            goal_starts=len(goals), completed_goals=sum(g['completed'] for _, g in goals),
            new_cell_goals_started=sum(g['episode_id'] == ep for g in new_goals),
            verified_new_cell_goals_completed=completed_new,
            unique_new_cells_at_completed_goals=len(completed_cells),
            new_sensor_voxels=sum(t['new_sensor_voxels'] for t in steps),
            assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in steps),
            longest_outside_launch_s=episode['longest_outside_launch_s'],
            maximum_excursion_m=episode['max_excursion_m']))
    check('native_integrity_and_safety', report['passed'] and all(report['checks'].values()))
    check('no_teleported_training', not report.get('teleport_diagnostic', False))
    result = dict(scope=__doc__, passed=not failures, failures=failures, selector=report['policy'],
        checkpoint_train_steps=report.get('comparison_checkpoint', {}).get('train_steps'),
        training_steps=report.get('training_summary', {}).get('train_steps', 0),
        episodes=episodes, new_cell_goals=new_goals,
        any_verified_new_cell_entry=any(g['verified_new_cell_goal_completed'] for g in new_goals),
        learning_improvement_proven=False, forest_or_swarm_success_proven=False)
    (directory / 'curriculum_progress_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'new_cell_goals'}, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    raise SystemExit(audit(args.directory))
