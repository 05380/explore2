#!/usr/bin/env python3
"""Bounded PPO continuation with full-episode checks between long segments."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_viewpoint_teacher_matched import exact_equal, sha

SEEDS = (20261020, 20261021)
PROTOCOL_FILES = ('plan/experiment-protocol.md', 'plan/review/method-experiment-traceability.md',
                  'tables/table-schema.md', 'figures/data-manifest.md')


def continuation_checks(reference, current):
    """Stop catastrophic regression; this is not an exploration-success test."""
    b, m = reference['metrics'], current['metrics']
    agents = current['per_agent_metrics']['agents']
    baseline_agents = reference['per_agent_metrics']['agents']
    checks = dict(
        evaluation_completed=bool(current.get('passed')),
        no_peer_collision=m['peer_collision_episodes'] == 0,
        at_most_two_static_collisions=m['obstacle_collision_episodes'] <= 2,
        at_most_two_total_collisions=m['collision_episodes'] <= 2,
        no_out_of_bounds=sum(m['out_of_bounds_episodes_per_world']) == 0,
        coverage_retained=m['home_coverage'] >= .75 * b['home_coverage'],
        weakest_region_retained=min(a['home_coverage_time_mean'] for a in agents) >=
            .5 * min(a['home_coverage_time_mean'] for a in baseline_agents),
        every_agent_forward=all(a['mean_body_vx_mps'] > .05 for a in agents),
        every_agent_expands=all(a['mean_max_radius_m'] > 8. for a in agents),
    )
    return dict(checks=checks, continue_training=all(checks.values()))


def main():
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference-eval-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--segments', type=int, default=2)
    parser.add_argument('--updates-per-segment', type=int, default=16)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.segments < 1 or args.updates_per_segment < 1 or (output / 'continuation_state.json').exists():
        parser.error('positive finite budget and new output required')
    for name in PROTOCOL_FILES:
        if not (output / name).is_file():
            parser.error(f'freeze protocol first: {name}')
    cfg = load_velocity_exploration_config(args.config)
    if cfg.get('training_teacher', {}).get('enabled', False):
        parser.error('this continuation is explicitly PPO without training teacher')
    if cfg['scenario']['agents_per_world'] != 3:
        parser.error('this protocol is frozen at three drones per world')
    if args.updates_per_segment * cfg['ppo']['num_steps'] < cfg['timing']['episode_steps']:
        parser.error('each segment must sample at least one complete episode window')
    start_path = args.checkpoint.resolve()
    initial = torch.load(start_path, map_location='cpu', weights_only=True)
    increment = 48 * 3 * cfg['ppo']['num_steps'] * args.updates_per_segment
    target = initial['agent_transitions'] + args.segments * increment
    if target > cfg['training']['total_agent_transitions']:
        parser.error('budget exceeds existing learning-rate denominator')
    references, reference_paths = {}, []
    for seed in SEEDS:
        path = args.reference_eval_dir.resolve() / f'evaluation_{seed}_240s.json'
        reference_paths.append(path)
        references[seed] = json.loads(path.read_text())
        if (references[seed].get('checkpoint_agent_transitions') != initial['agent_transitions'] or
                references[seed].get('checkpoint_update') != initial['update_index'] or
                references[seed].get('steps') != 2400 or references[seed].get('worlds') != 8 or
                not references[seed].get('deterministic') or not references[seed].get('passed')):
            parser.error('reference evaluation must match the initial checkpoint and frozen full-episode protocol')
        if not continuation_checks(references[seed], references[seed])['continue_training']:
            parser.error('initial checkpoint does not pass the continuation behavior checks')

    configs = []
    for index in range(args.segments):
        folder = output / f'segment_{index:03d}'
        folder.mkdir()
        settings = deepcopy(cfg)
        settings['training']['output_dir'] = str(folder / 'train')
        path = folder / 'experiment.yaml'
        path.write_text(yaml.safe_dump(settings, sort_keys=False))
        configs.append(path)
    evaluation_config = output / 'evaluation_without_teacher.yaml'
    evaluation_config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    snapshot = output / 'source_snapshot'
    files = list((ROOT / 'training/racer_rmappo').rglob('*.py'))
    files += list((ROOT / 'training/racer_rmappo/su17').glob('*.yaml'))
    files += [ROOT / 'training/racer_rmappo/su17/SOURCE.json']
    files += [ROOT / 'training/scripts' / name for name in (
        'run_velocity_long_continuation.py', 'run_viewpoint_teacher_matched.py',
        'train_velocity_exploration.py', 'evaluate_velocity_exploration.py', 'run_navrl_isaac_python.sh',
        'plot_velocity_reward_breakdown.py', 'plot_velocity_exploration_training.py')]
    files += [ROOT / 'configs' / name for name in (
        'isaac_single.yaml', 'planned_site_preview.yaml', 'exploration_v3_vehicle.yaml')]
    manifest = {}
    for path in files:
        relative = path.relative_to(ROOT)
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest[str(relative)] = sha(path)
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    frozen_paths = [output / name for name in PROTOCOL_FILES]
    frozen_paths += configs + [evaluation_config, args.config.resolve(), start_path] + reference_paths
    frozen = {str(path): sha(path) for path in frozen_paths}
    (output / 'protocol_manifest.json').write_text(json.dumps(frozen, indent=2) + '\n')
    state_path = output / 'continuation_state.json'
    state = dict(status='running', phase='starting', pid=os.getpid(), jobs=[],
                 started_at=datetime.now(timezone.utc).isoformat(), source_checkpoint=str(start_path),
                 planned_additional_updates=args.segments * args.updates_per_segment,
                 updates_per_segment=args.updates_per_segment, target_agent_transitions=target,
                 target_global_update=initial['update_index'] + args.segments * args.updates_per_segment,
                 worlds=48, agents_per_world=3, train_layout_seed=20261017,
                 evaluation_layout_seeds=list(SEEDS), evaluation_steps=2400, segments_completed=0,
                 teacher_enabled=False, automatic_budget_extension=False)

    def write():
        temporary = state_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    def unchanged():
        return all(sha(ROOT / name) == digest for name, digest in manifest.items()) and all(
            sha(name) == digest for name, digest in frozen.items())

    def run(name, command):
        if not unchanged():
            raise RuntimeError('frozen source or input changed')
        log_path = output / (name + '.log')
        with log_path.open('w') as log:
            child = subprocess.Popen([str(value) for value in command], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT)
            state.update(phase=name, child_pid=child.pid)
            state['jobs'].append(dict(name=name, pid=child.pid, log=str(log_path),
                                      command=[str(value) for value in command],
                                      started_at=datetime.now(timezone.utc).isoformat()))
            write()
            code = child.wait()
        state['jobs'][-1].update(exit_code=code, finished_at=datetime.now(timezone.utc).isoformat())
        write()
        if code or not unchanged():
            raise RuntimeError(f'{name} exited {code} or frozen inputs changed')

    write()
    previous = start_path
    best_score = sum(r['metrics']['home_coverage'] for r in references.values()) / len(SEEDS)
    recommendation = dict(checkpoint=str(start_path), score=best_score, source='validated_u42_baseline')
    (output / 'recommended_checkpoint.json').write_text(json.dumps(recommendation, indent=2) + '\n')
    try:
        wrapper = ROOT / 'training/scripts/run_navrl_isaac_python.sh'
        for index, config in enumerate(configs):
            folder = config.parent
            run(f'segment_{index:03d}_train', [wrapper, ROOT / 'training/scripts/train_velocity_exploration.py',
                '--config', config, '--resume', previous, '--num-worlds', 48,
                '--max-updates', args.updates_per_segment, '--layout-seed', 20261017,
                '--output-dir', folder / 'train', '--record-diagnostics'])
            before = torch.load(previous, map_location='cpu', weights_only=True)
            resumed = torch.load(folder / 'train/checkpoint_start.pt', map_location='cpu', weights_only=True)
            checks = {key: exact_equal(before[key], resumed[key]) for key in (
                'actor', 'critic', 'optimizer', 'update_index', 'agent_transitions',
                'teacher_origin_agent_transitions', 'flight_model_contract')}
            completed = json.loads((folder / 'train/completed.json').read_text())
            rows = [json.loads(line) for line in (folder / 'train/metrics.jsonl').read_text().splitlines()]
            checks.update(exact_update_budget=len(rows) == args.updates_per_segment and completed['updates'] ==
                          initial['update_index'] + (index + 1) * args.updates_per_segment,
                          exact_transition_budget=completed['agent_transitions'] == initial['agent_transitions'] +
                          (index + 1) * increment, training_completed=completed['passed'])
            (folder / 'continuation_verification.json').write_text(json.dumps(checks, indent=2) + '\n')
            if not all(checks.values()):
                raise RuntimeError('checkpoint continuation or budget verification failed')
            reports, behavior = {}, {}
            previous = folder / 'train/checkpoint_final.pt'
            for seed in SEEDS:
                destination = folder / f'evaluation_{seed}_240s.json'
                run(f'segment_{index:03d}_eval_{seed}', [wrapper,
                    ROOT / 'training/scripts/evaluate_velocity_exploration.py', '--config', evaluation_config,
                    '--isaac-config', snapshot / 'configs/isaac_single.yaml', '--checkpoint', previous,
                    '--num-worlds', 8, '--steps', 2400, '--seed', 0, '--layout-seed', seed, '--output', destination])
                reports[seed] = json.loads(destination.read_text())
                behavior[str(seed)] = continuation_checks(references[seed], reports[seed])
            passed = all(result['continue_training'] for result in behavior.values())
            (folder / 'behavior_checks.json').write_text(json.dumps(behavior, indent=2) + '\n')
            os.environ.setdefault('MPLCONFIGDIR', '/tmp/racer_velocity_long_mpl')
            os.environ.setdefault('MPLBACKEND', 'Agg')
            for name, script in (('training', 'plot_velocity_exploration_training.py'),
                                 ('reward_breakdown', 'plot_velocity_reward_breakdown.py')):
                run(f'segment_{index:03d}_{name}_plot', ['/home/lww4090/anaconda3/bin/python',
                    ROOT / 'training/scripts' / script, folder / 'train/metrics.jsonl',
                    '--output', folder / 'figures' / (name + '.png')])
            score = sum(report['metrics']['home_coverage'] for report in reports.values()) / len(SEEDS)
            if passed and score > best_score:
                best_score = score
                recommendation = dict(checkpoint=str(previous), score=score, source=f'segment_{index:03d}',
                                      note='Highest mean region-coverage score among candidates passing continuation checks; not exploration completion.')
                (output / 'recommended_checkpoint.json').write_text(json.dumps(recommendation, indent=2) + '\n')
            state.update(segments_completed=index + 1, latest_checkpoint=str(previous),
                         latest_agent_transitions=completed['agent_transitions'], latest_update=completed['updates'],
                         latest_behavior_checks=behavior, recommended_checkpoint=recommendation)
            write()
            if not passed:
                state.update(status='stopped_behavior_regression', phase='stopped_behavior_regression')
                break
        else:
            state.update(status='completed', phase='completed')
        state['source_unchanged'] = unchanged()
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at'] = datetime.now(timezone.utc).isoformat()
        write()
    return 1 if state['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
