#!/usr/bin/env python3
"""Audit duration transfer separately from integrity, learning and mastery."""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from summarize_c1b_straight_pilot import east_progress

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / 'training/racer_rmappo').is_dir():
    ROOT = Path(__file__).resolve().parent.parent / 'frozen/training'
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.exploration_mapping import FREE, UNKNOWN, OCCUPIED, MapSpec, MapSnapshot
from racer_rmappo.exploration_planning import clearance_offsets, clearance_mask, _reachable
from racer_rmappo.native_trajectory import VehicleLimits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duration_only(new, old):
    """Reject any unannounced change, including reward, camera or selector."""
    restored = copy.deepcopy(new)
    for key in ['episode_steps', 'eval_steps']:
        restored['candidate_ppo'][key] = old['candidate_ppo'][key]
    restored['comparison']['steps'] = old['comparison']['steps']
    return restored == old


def prefix_comparison(directory, baseline, report, old):
    n = len(old['transitions'])
    assert n == 96 and len(report['transitions']) >= n
    checks = {}
    with np.load(directory / 'comparison_observations.npz') as a, np.load(baseline / 'comparison_observations.npz') as b:
        actions_equal = a['action'][:n] == b['action']
        changed = np.flatnonzero(~actions_equal)
        checks['actions_exact'] = bool(actions_equal.all())
        checks['all_other_policy_tensors_exact'] = all(np.array_equal(a[k][:n], b[k]) for k in b.files if k not in ['ego', 'action', 'batch_id'])
        checks['ego_except_time_exact'] = np.array_equal(np.delete(a['ego'][:n], 14, axis=1), np.delete(b['ego'], 14, axis=1))
        checks['remaining_time_new_contract'] = np.allclose(a['ego'][:, 14], 1 - np.arange(len(a['ego'])) / 360., rtol=0, atol=1e-7)
        checks['remaining_time_old_contract'] = np.allclose(b['ego'][:, 14], 1 - np.arange(n) / 96., rtol=0, atol=1e-7)
        first_changed_action = int(changed[0]) + 1 if len(changed) else None
    checks['control_trace_exact'] = report['trace'][:len(old['trace'])] == old['trace']
    checks['transitions_except_truncation_exact'] = [{k: v for k, v in t.items() if k != 'truncated'} for t in report['transitions'][:n]] == [{k: v for k, v in t.items() if k != 'truncated'} for t in old['transitions']]
    fields = ['depth', 'state_after', 'sensor_seen_after', 'trusted_launch', 'position', 'orientation_wxyz']
    frame_mismatches = {key: [] for key in fields}
    for i, old_frame in enumerate(old['frames']):
        with np.load(directory / report['frames'][i]['depth_evidence_path']) as a, np.load(baseline / old_frame['depth_evidence_path']) as b:
            for key in fields:
                if not np.array_equal(a[key], b[key], equal_nan=True):
                    frame_mismatches[key].append(i)
    checks['sensor_map_pose_frames_exact'] = not any(frame_mismatches.values())
    return dict(exact_except_declared_time_feature=bool(all(checks.values())), checks={k: bool(v) for k, v in checks.items()},
        first_different_action_step=first_changed_action, matching_actions=int(actions_equal.sum()), decisions=n,
        frames=len(old['frames']), mismatch_frame_counts={k: len(v) for k, v in frame_mismatches.items()},
        first_mismatch_sequence={k: v[0] if v else None for k, v in frame_mismatches.items()})



def boundary_diagnostic(directory, report, spec, gap):
    """Describe the whole observed eastern edge; never send this into policy."""
    bounds = (report['config']['scene']['flight_bounds_min_m'], report['config']['scene']['flight_bounds_max_m'])
    mode = report['task_config']['planning']['clearance_mode']
    offsets = np.asarray(clearance_offsets(spec.resolution, gap, mode))
    rows = []
    for index in [i for i in [0, 480, 900, 1350, 1800] if i < len(report['frames'])]:
        frame = report['frames'][index]
        with np.load(directory / frame['depth_evidence_path']) as data:
            snapshot = MapSnapshot(spec, frame['stamp']['episode_id'], int(data['map_revision_after']), float(data['time_s']), data['state_after'], data['sensor_seen_after'], data['trusted_launch'])
            safe = clearance_mask(snapshot, gap, bounds, mode=mode)
            parents, _ = _reachable(snapshot, safe, data['position'], start_clearance_m=gap, bounds=bounds)
            assert parents, 'executed position has no certified connected graph'
            points = np.asarray([spec.center(c) for c in parents])
            eastern_x = max(c[0] for c in parents)
            fringe = sorted((c[0] + 1, c[1], c[2]) for c in parents if c[0] == eastern_x)
            neighbors = []
            for cell in fringe:
                if not spec.contains(cell):
                    continue
                support = np.asarray(cell) + offsets
                if np.any(support < 0) or np.any(support >= spec.shape):
                    continue
                values = snapshot.state[tuple(support.T)]
                unknown = support[values == UNKNOWN]
                heights, counts = np.unique([float(spec.center(c)[2]) for c in unknown], return_counts=True)
                neighbors.append(dict(cell=list(cell), position_m=spec.center(cell).tolist(),
                    center_state=int(snapshot.state[cell]), whole_cell_safe=bool(safe[cell]),
                    unknown_support=int(np.sum(values == UNKNOWN)), occupied_support=int(np.sum(values == OCCUPIED)),
                    unknown_by_height_m={str(float(z)): int(n) for z, n in zip(heights, counts)}))
            eligible = [n for n in neighbors if n['center_state'] == FREE and not n['occupied_support']]
            rows.append(dict(elapsed_s=frame['stamp']['time_s'] - report['frames'][0]['stamp']['time_s'],
                connected_cells=len(parents), connected_center_min_m=points.min(0).tolist(), connected_center_max_m=points.max(0).tolist(),
                eastern_neighbor_count=len(neighbors), eastern_neighbors_blocked_only_by_unknown=len(eligible),
                minimum_missing_support_for_eastern_neighbor=min((n['unknown_support'] for n in eligible), default=None),
                eastern_neighbors=neighbors))
    return rows


def analyze_case(root, item, protocol):
    parent = Path(protocol['parent'])
    directory = root / item['name']
    baseline = parent / ('panorama__' + item['variant'])
    read = lambda path: json.loads(path.read_text())
    r = read(directory / 'report.json')
    old = read(baseline / 'report.json')
    audit = read(directory / 'evaluation_gate.json')
    previous = read(baseline / 'evaluation_gate.json')
    depth = read(directory / 'depth_evidence_audit.json')
    progress = read(directory / 'curriculum_progress_audit.json')
    frozen = root / 'frozen/training'
    s = audit['summary']
    checks = dict(native_and_full_audit=r['passed'] and all(r['checks'].values()) and audit['passed'] and all(audit['checks'].values()) and depth['passed'] and progress['passed'],
        report_hash=sha(directory / 'report.json') == audit['report_sha256'],
        baseline_audited=previous['passed'] and sha(baseline / 'report.json') == previous['report_sha256'],
        runtime_exact=all(sha(frozen / p) == h for p, h in r['source_sha256'].items()),
        same_execution_code={p: h for p, h in r['source_sha256'].items() if p.endswith('.py')} == {p: h for p, h in old['source_sha256'].items() if p.endswith('.py')},
        same_physics=r['config'] == old['config'] and r['vehicle'] == old['vehicle'],
        only_duration_changed=duration_only(r['task_config'], old['task_config']),
        task_exact=r['task_config'] == yaml.safe_load((frozen / 'configs' / item['config']).read_text()),
        full_budget=s['eval_steps'] == 360 == len(r['transitions']) and math.isclose(sum(t['elapsed_s'] for t in r['transitions']), 360., abs_tol=1e-4),
        depth_complete=depth['passed'] and depth['frames'] == len(r['frames']) == len(list((directory / 'depth_frames').glob('*.npz'))) == 1801,
        no_updates=r['checks']['no_parameter_changes'] and not r.get('training_updates'))
    with np.load(directory / 'initial_map.npz') as a, np.load(baseline / 'initial_map.npz') as b:
        checks['same_initial_depth_map_pose'] = all(np.array_equal(a[k], b[k], equal_nan=True) for k in ['depth', 'state', 'sensor_seen', 'trusted_launch', 'position', 'orientation_wxyz'])
    if item['checkpoint'] is not None:
        checks['same_frozen_model'] = r['comparison_checkpoint']['sha256'] == old['comparison_checkpoint']['sha256'] == protocol['checkpoints']['after']['sha256']
    measured = east_progress(r, progress, protocol['suite']['gate']['minimum_observed_completion_x_m'])
    g = protocol['suite']['gate']
    criteria = dict(new_information=s['new_sensor_voxels'] >= g['minimum_new_voxels'],
        new_safe_cells=s['first_certified_connected_cells'] >= g['minimum_new_safe_cells'],
        reached_new_cells=s['distinct_new_cells_with_completed_observation'] >= g['minimum_new_cells_observed'],
        sustained_east_motion=measured['longest_east_of_launch_s'] >= g['minimum_east_of_launch_s'],
        completed_far_observation=len(measured['verified_far_observed_goals']) >= g['minimum_far_observed_goals'],
        outer_gap=s['run_minimum_outer_gap_m'] >= g['minimum_outer_gap_m'],
        planner_failures=s['planner_failures'] <= g['maximum_planner_failures'],
        safety_overrides=s['safety_overrides'] <= g['maximum_safety_overrides'],
        terminations=s['terminated'] <= g['maximum_terminations'])
    valid_east = [i + 1 for i, d in enumerate(r['decisions']) if any(p is not None and d['action_mask'][j] and p['position_m'][0] > r['task_config']['map']['surveyed_launch_max_m'][0] for j, p in enumerate(d['batch']['slots']))]
    present_east = [i + 1 for i, d in enumerate(r['decisions']) if any(p is not None and p['position_m'][0] > r['task_config']['map']['surveyed_launch_max_m'][0] for p in d['batch']['slots'])]
    reachable_outside = [row['step'] for row in r['comparison_records'] if row['diagnostic']['reachable_outside_launch_cells'] > 0]
    prefix = prefix_comparison(directory, baseline, r, old)
    checks['declared_time_feature_only'] = prefix['checks']['remaining_time_new_contract'] and prefix['checks']['remaining_time_old_contract']
    probe = protocol['suite']['support_diagnostic']
    m = r['task_config']['map']
    grid = MapSpec(tuple(m['origin']), tuple(m['shape']), m['resolution'], m['frame_id'])
    gap = VehicleLimits.from_config(r['vehicle']).obstacle_center_distance + r['task_config']['planning']['tracking_margin_m']
    support = np.array(probe['probe_cell']) + np.array(clearance_offsets(grid.resolution, gap, r['task_config']['planning']['clearance_mode']))
    missing = np.array(probe['reference_missing_cells'])
    with np.load(directory / 'final_map.npz') as data:
        support_diagnostic = dict(reference_free=int(np.sum((data['state'][tuple(missing.T)] == FREE) & data['sensor_seen'][tuple(missing.T)])),
            whole_probe_unknown=int(np.sum(data['state'][tuple(support.T)] == UNKNOWN)),
            whole_probe_occupied=int(np.sum(data['state'][tuple(support.T)] == OCCUPIED)))
    blocks = []
    for start, stop in [(0, 96), (96, 180), (180, 270), (270, 360)]:
        ts = r['transitions'][start:stop]
        blocks.append(dict(start_s=start, end_s=stop, new_voxels=sum(t['new_sensor_voxels'] for t in ts),
            new_safe_cells=sum(t['first_certified_cells_this_step'] for t in ts),
            reward=sum(t['reward'] for t in ts), zero_information_steps=sum(t['new_sensor_voxels'] == 0 for t in ts)))
    result = dict(passed=all(checks.values()), checks=checks, summary=s, baseline_summary=previous['summary'],
        outward_gate_passed=all(criteria.values()), outward_checks=criteria, **measured,
        first_valid_east_candidate_step=valid_east[0] if valid_east else None,
        first_present_east_candidate_step=present_east[0] if present_east else None,
        first_decision_with_reachable_outside=reachable_outside[0] if reachable_outside else None,
        final_transition_new_safe_cells=r['transitions'][-1]['first_certified_cells_this_step'],
        decisions_with_valid_east_candidate=len(valid_east), prefix_comparison=prefix,
        support_diagnostic=support_diagnostic, boundary_diagnostic=boundary_diagnostic(directory, r, grid, gap),
        baseline_boundary_diagnostic=boundary_diagnostic(baseline, old, grid, gap), progress_blocks=blocks,
        last_24_steps_new_voxels=sum(t['new_sensor_voxels'] for t in r['transitions'][-24:]))
    (directory / 'duration_analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def analyze(root, variant=None):
    read = lambda path: json.loads(path.read_text())
    protocol = read(root / 'protocol.json')
    assert protocol['schema'] == 'c1b_duration_probe_v1'
    parent = Path(protocol['parent'])
    frozen = root / 'frozen/training'
    manifest = read(root / 'source_manifest.json')
    checks = dict(frozen_sources=sha(root / 'source_manifest.json') == protocol['source_manifest_sha256'] and all(sha(frozen / p) == h for p, h in manifest.items()),
        frozen_suite=sha(root / 'suite.yaml') == protocol['suite_sha256'] and yaml.safe_load((root / 'suite.yaml').read_text()) == protocol['suite'],
        original_gate_unchanged=protocol['suite']['gate'] == read(parent / 'protocol.json')['suite']['gate'],
        parent_verified_and_preserved=read(parent / 'verification.json')['passed'] and sha(parent / 'verification.json') == protocol['parent_verification_sha256'],
        previous_failure_preserved=not read(parent / 'panorama_probe_summary.json')['outward_gate_passed'] and all(sha(Path(p)) == h for p, h in protocol['suite']['reference_reports_sha256'].items()),
        checkpoint_preserved=all(sha(root / c['file']) == c['sha256'] == sha(Path(c['source'])) for c in protocol['checkpoints'].values()),
        no_training=protocol['training_steps'] == 0)
    cases = {}
    for item in protocol['planned']:
        if variant is not None and item['variant'] != variant:
            continue
        result = analyze_case(root, item, protocol)
        cases[item['variant']] = result
        checks.update({item['name'] + ':' + k: v for k, v in result['checks'].items()})
    if variant is None:
        status = read(root / 'driver_status.json')
        checks['all_three_runs_and_audits_completed'] = status['status'] == 'complete' and status['completed_cases'] == len(cases) == 3 and len(status['stages']) == 6 and all(s['exit_code'] == 0 for s in status['stages'])
    passing = [k for k, v in cases.items() if v['outward_gate_passed']]
    result = dict(passed=bool(all(checks.values())), checks=checks, failures=[k for k, v in checks.items() if not v],
        cases=cases, passing_selectors=passing, feasibility_gate_passed=bool(passing) and all(checks.values()),
        depth_frames=len(cases) * 1801, training_steps=0,
        scope='Measured 360 s feasibility on one scene; time feature affects PPO. Prefix analysis separates clean rule duration comparison. Not mastery, learning, whole-map or swarm success.')
    dest = root / ('duration_summary.json' if variant is None else 'duration_partial_' + variant + '.json')
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], failures=result['failures'], feasibility=result['feasibility_gate_passed'],
        cases={k: dict(new_voxels=v['summary']['new_sensor_voxels'], safe_cells=v['summary']['first_certified_connected_cells'],
            reached_observed=v['summary']['distinct_new_cells_with_completed_observation'], max_x=v['maximum_actual_x_m'],
            outside_s=v['longest_east_of_launch_s'], far_goals=len(v['verified_far_observed_goals']),
            prefix_exact=v['prefix_comparison']['exact_except_declared_time_feature'], outward_passed=v['outward_gate_passed']) for k, v in cases.items()}), indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variant', choices=['rule', 'after_greedy', 'after_sampled'])
    args = parser.parse_args()
    result = analyze(args.root.resolve(), args.variant)
    raise SystemExit(0 if result['passed'] else 2)
