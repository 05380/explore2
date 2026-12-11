#!/usr/bin/env python3
"""Summarize the bounded real-Isaac short-course pilot and matched holdout checks."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_feedback_ablation import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    cases = {
        'room_rule_valid': None,
        'room_default_rule': None,
        'room_ppo': None,
        'room_initial': root / 'room_ppo/initial_policy.pt',
        'shifted_initial': root / 'room_ppo/initial_policy.pt',
        'shifted_trained': root / 'room_ppo/candidate_policy.pt',
    }
    results = {}
    reports = {}
    for name, checkpoint in cases.items():
        directory = root / name
        if not (directory / 'report.json').exists():
            continue
        reports[name] = json.loads((directory / 'report.json').read_text())
        results[name] = summarize(directory, checkpoint)
        path = directory / 'curriculum_progress_audit.json'
        if path.exists():
            progress = json.loads(path.read_text())
            assert progress['passed'], name + ': failed progress integrity audit'
            results[name]['episode_progress'] = progress['episodes']
            results[name]['audited_unique_new_cell_arrivals'] = sum(
                ep['unique_new_cells_at_completed_goals'] for ep in progress['episodes'] if ep['phase'] == 'eval')
            results[name]['audited_new_cell_goal_completions'] = sum(
                ep['verified_new_cell_goals_completed'] for ep in progress['episodes'] if ep['phase'] == 'eval')
            results[name]['audited_new_pose_goals_completed'] = sum(
                g['phase'] == 'eval' and g['observed'] and all(g['checks'].values())
                for g in progress['new_cell_goals'])
            results[name]['audited_training_new_pose_goals_completed'] = sum(
                g['phase'] == 'train' and g['observed'] and all(g['checks'].values())
                for g in progress['new_cell_goals'])
            results[name]['audited_training_opening_episodes'] = sum(
                ep['first_certified_connected_cells'] > 0 for ep in progress['episodes'] if ep['phase'] == 'train')
            results[name]['audited_training_new_cell_goal_completions'] = sum(
                ep['verified_new_cell_goals_completed'] for ep in progress['episodes'] if ep['phase'] == 'train')
    pairs = {}
    for label, before, after in [('training_room', 'room_initial', 'room_ppo'),
                                 ('heldout_shifted_room', 'shifted_initial', 'shifted_trained')]:
        if before not in results or after not in results:
            continue
        a, b = results[before], results[after]
        ra, rb = reports[before], reports[after]
        assert ra['config'] == rb['config'] and ra['vehicle'] == rb['vehicle']
        assert ra['task_config'] == rb['task_config']
        assert a['eval_steps'] == b['eval_steps'] == 48
        assert a['checkpoint_train_steps'] == 0 and b['checkpoint_train_steps'] == 256
        pairs[label] = dict(matched_conditions=True, delta_new_sensor_voxels=b['new_sensor_voxels']-a['new_sensor_voxels'],
            delta_assigned_new_sensor_voxels=b['assigned_new_sensor_voxels']-a['assigned_new_sensor_voxels'],
            delta_first_connected_cells=b['first_certified_connected_cells']-a['first_certified_connected_cells'],
            delta_audited_unique_new_cell_arrivals=b.get('audited_unique_new_cell_arrivals',0)-a.get('audited_unique_new_cell_arrivals',0),
            delta_return=b['return_sum']-a['return_sum'])
    if 'room_initial' in results and 'shifted_initial' in results:
        assert results['room_initial']['checkpoint_parameter_sha256'] == results['shifted_initial']['checkpoint_parameter_sha256']
    if 'room_ppo' in results and 'shifted_trained' in results:
        assert results['room_ppo']['checkpoint_parameter_sha256'] == results['shifted_trained']['checkpoint_parameter_sha256']
    complete = len(results) == len(cases) and all('episode_progress' in r for r in results.values())
    output = dict(scope=__doc__, complete=complete, cases=results, matched_pairs=pairs,
        training_seed=7, one_training_scene=True, heldout_scope='one +0.3 m X / -0.2 m Y rigid room shift, no finetuning',
        sensor='unchanged default camera for all PPO runs, depth 0.2-5 m; separate wide-FOV rule feasibility probe',
        no_statistical_or_forest_generalization_claim=True, no_swarm_claim=True,
        room_limits_do_not_require_exit_from_surveyed_launch_prior=True)
    path = root / ('course_summary.json' if complete else 'course_summary_partial.json')
    path.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
