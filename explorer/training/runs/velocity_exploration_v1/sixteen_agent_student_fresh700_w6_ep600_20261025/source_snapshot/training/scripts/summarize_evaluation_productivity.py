#!/usr/bin/env python3
"""Read-only productivity diagnosis of an independently audited Isaac evaluation.

OBSERVED means an accepted map update, not necessarily new information. Goal
feedback includes the flight to the target; it is not a stationary sensor gain.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_view(record, pose):
    turn = record['yaw_rad'] - pose['yaw_rad']
    return (math.dist(record['position_m'], pose['position_m']) < .6 and
            abs(math.atan2(math.sin(turn), math.cos(turn))) < .4)


def zero_progress(record):
    return (record['new_sensor_voxels'] == 0 and record['newly_connected_cells'] == 0
            and record['support_cells_measured_free'] == 0)


def summarize(directory, window_steps=60):
    if type(window_steps) is not int or window_steps < 1:
        raise ValueError('positive integer window size required')
    report_path = directory / 'report.json'
    report = json.loads(report_path.read_text())
    gate = json.loads((directory / 'evaluation_gate.json').read_text())
    if not gate['passed'] or sha(report_path) != gate['report_sha256']:
        raise ValueError('Unchanged independently audited evaluation required')
    transitions = report['transitions']
    records = report['comparison_records']
    if len(transitions) != len(records) or not transitions:
        raise ValueError('one record per transition required')
    if len({t['episode_id'] for t in transitions}) != 1 or any(t['phase'] != 'eval' for t in transitions):
        raise ValueError('one fixed-policy evaluation episode required')
    if any(not math.isclose(t['elapsed_s'], 1., abs_tol=1e-6) for t in transitions):
        raise ValueError('This diagnostic uses one-second decisions')
    feedback = report['execution_feedback']
    outcomes = {r['start_time_s']: r for r in feedback}
    if len(outcomes) != len(feedback):
        raise ValueError('duplicate feedback start time')
    t0 = transitions[0]['start_time_s']
    choices = {d['batch']['batch_id']: d for d in report['decisions']}
    goal_rows = []
    for i, goal in enumerate(report['goals']):
        result = outcomes.get(goal['start_time_s'])
        if result is not None and result['outcome'] != goal['status']:
            raise ValueError('goal and feedback outcome differ')
        decision = choices[goal['batch_id']]
        # Same causal matching envelope used by the existing feedback observation.
        past = [r for r in feedback if r['episode_id'] == goal['episode_id']
                and r['time_s'] <= decision['time_s'] + 1e-8
                and r['map_revision'] <= decision['batch']['map_revision']
                and same_view(r, goal['pose'])]
        previous = max(past, key=lambda r: r['time_s']) if past else None
        goal_rows.append(dict(goal_index=i, start_step=round(goal['start_time_s'] - t0),
            start_time_s=goal['start_time_s'], end_time_s=goal.get('end_time_s'),
            position_m=goal['pose']['position_m'], yaw_rad=goal['pose']['yaw_rad'],
            status=goal['status'], completed=goal['completed'], feedback_closed=result is not None,
            execution_new_voxels=result['new_sensor_voxels'] if result else None,
            execution_new_connected_cells=result['newly_connected_cells'] if result else None,
            resolved_support_cells=result['support_cells_measured_free'] if result else None,
            zero_progress=result is not None and zero_progress(result),
            previous_matching_result_time_s=previous['time_s'] if previous else None,
            previous_matching_result_zero_progress=previous is not None and zero_progress(previous),
            arrival_credited=bool(goal.get('first_arrival', {}).get('credited', False))))
    windows = []
    for first in range(0, len(transitions), window_steps):
        ts = transitions[first:first+window_steps]
        rs = records[first:first+window_steps]
        lo, hi = ts[0]['start_time_s'], ts[-1]['end_time_s']
        ended = [g for g in goal_rows if g['end_time_s'] is not None and lo < g['end_time_s'] <= hi+1e-8]
        selected = [g for g in goal_rows if first <= g['start_step'] < first+len(ts)]
        parts = {k: sum(t['reward_components'].get(k, 0.) for t in ts)
                 for k in sorted({k for t in ts for k in t['reward_components']})}
        total = sum(t['reward'] for t in ts)
        if not math.isclose(total, sum(parts.values()), abs_tol=1e-7):
            raise ValueError('reward components do not reconcile')
        windows.append(dict(first_step=first, last_step_exclusive=first+len(ts),
            elapsed_s=sum(t['elapsed_s'] for t in ts),
            new_voxels=sum(t['new_sensor_voxels'] for t in ts),
            assigned_new_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),
            new_connected_cells=sum(t['first_certified_cells_this_step'] for t in ts),
            outside_candidate_opportunities=sum(r['diagnostic']['valid_outside_launch_count']>0 for r in rs),
            planner_failures=sum(t['planner_failed'] for t in ts),
            completed_goals=sum(g['completed'] for g in ended),
            completed_goals_zero_progress=sum(g['completed'] and g['zero_progress'] for g in ended),
            repeated_zero_progress_view_selections=sum(g['previous_matching_result_zero_progress'] for g in selected),
            requested_actions=dict(Counter(t['requested'] for t in ts)),
            reward_components=parts, total_return=total,
            unshaped_return=total-parts.get('task_potential', 0.)))
    completed = [g for g in goal_rows if g['completed']]
    repeated = [g for g in goal_rows if g['previous_matching_result_zero_progress']]
    closed_repeated = [g for g in repeated if g['feedback_closed']]
    result = dict(directory=str(directory.resolve()), report_sha256=sha(report_path),
        gate_sha256=sha(directory/'evaluation_gate.json'), policy=report['policy'],
        steps=len(transitions), windows=windows, goals=goal_rows,
        totals=dict(selected_goals=len(goal_rows), completed_goals=len(completed),
            completed_goals_zero_progress=sum(g['zero_progress'] for g in completed),
            closed_feedback_records=len(feedback), closed_zero_progress=sum(zero_progress(r) for r in feedback),
            repeated_zero_progress_view_selections=len(repeated),
            closed_repeated_zero_progress_views=len(closed_repeated),
            repeated_views_with_new_voxels=sum(g['execution_new_voxels']>0 for g in closed_repeated),
            repeated_views_with_new_connected_cells=sum(g['execution_new_connected_cells']>0 for g in closed_repeated),
            reward_components={k:sum(t['reward_components'].get(k,0.) for t in transitions)
                               for k in sorted({k for t in transitions for k in t['reward_components']})}),
        interpretation=['OBSERVED is an accepted map update, not a novelty or task-completion claim.',
            'Goal outcome novelty includes transit; time-window novelty is strictly within that window.',
            'A formerly empty view can become useful after map/pose changes; this diagnostic does not ban retries.',
            'No policy, map, reward, source checkpoint or frozen experiment was modified.',
            'This is a fixed-policy diagnostic, not evidence that ongoing training improved.'])
    if sum(w['completed_goals'] for w in windows) != len(completed):
        raise ValueError('window goal counts do not reconcile')
    if sum(w['repeated_zero_progress_view_selections'] for w in windows) != len(repeated):
        raise ValueError('window selection counts do not reconcile')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories',type=Path,nargs='+')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=dict(evaluations=[summarize(p) for p in args.directories],script_sha256=sha(Path(__file__)))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{'directory':r['directory'],'totals':r['totals'],'windows':r['windows']} for r in result['evaluations']],indent=2))
