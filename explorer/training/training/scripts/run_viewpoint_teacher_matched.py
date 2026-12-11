#!/usr/bin/env python3
"""Finite, matched-budget continuation with and without training-only guidance."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
WRAPPER = ROOT / 'training/scripts/run_navrl_isaac_python.sh'
PROTOCOL_FILES = ('plan/experiment-protocol.md', 'plan/review/method-experiment-traceability.md',
                  'tables/table-schema.md', 'figures/data-manifest.md')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_equal(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            exact_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(
            exact_equal(a, b) for a, b in zip(left, right))
    return left == right


def comparison(baseline, guided):
    """Predeclared behavioral checks; neither report's technical 'passed' is success."""
    b, g = baseline['metrics'], guided['metrics']
    ba, ga = baseline['per_agent_metrics']['agents'], guided['per_agent_metrics']['agents']
    checks = dict(
        coverage_at_least_five_percent_better=g['home_coverage'] >= 1.05 * b['home_coverage'],
        weakest_region_coverage_better=min(a['home_coverage_time_mean'] for a in ga) >=
            1.05 * min(a['home_coverage_time_mean'] for a in ba),
        every_agent_forward_above_005=all(a['mean_body_vx_mps'] > .05 for a in ga),
        every_agent_mean_max_radius_above_5m=all(a['mean_max_radius_m'] > 5. for a in ga),
        no_extra_static_collisions=g['obstacle_collision_episodes'] <= b['obstacle_collision_episodes'],
        no_peer_collision=g['peer_collision_episodes'] == 0,
        no_out_of_bounds=sum(g['out_of_bounds_episodes_per_world']) == 0,
    )
    return dict(checks=checks, eligible_for_larger_budget=all(checks.values()),
                baseline_metrics=b, guided_metrics=g, baseline_per_agent=ba, guided_per_agent=ga)


def main():
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    from racer_rmappo.velocity_imitation import validate_teacher_receipt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--teacher-validation-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--additional-updates', type=int, default=12)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.additional_updates < 1 or (output / 'experiment_state.json').exists():
        parser.error('positive budget and a new experiment directory required')
    for name in PROTOCOL_FILES:
        if not (output / name).is_file():
            parser.error(f'freeze protocol first: {name}')
    cfg = load_velocity_exploration_config(args.config)
    receipt = validate_teacher_receipt(args.teacher_validation_report, cfg['training_teacher'])
    source = args.checkpoint.resolve()
    initial = torch.load(source, map_location='cpu', weights_only=True)
    if initial.get('flight_model_contract') != receipt['flight_model_contract']:
        parser.error('checkpoint and native teacher flight contracts differ')
    worlds, agents = 48, 3
    if cfg['scenario']['agents_per_world'] != agents:
        parser.error('this experiment is frozen at three agents')
    increment = worlds * agents * int(cfg['ppo']['num_steps']) * args.additional_updates
    target_update = initial['update_index'] + args.additional_updates
    target_transitions = initial['agent_transitions'] + increment
    if target_transitions > cfg['training']['total_agent_transitions']:
        parser.error('budget exceeds the existing learning-rate denominator')

    configs = {}
    for branch in ('baseline', 'guided'):
        branch_dir = output / branch
        branch_dir.mkdir()
        current = deepcopy(cfg)
        current['training']['output_dir'] = str(branch_dir / 'train')
        if branch == 'baseline':
            current['training_teacher'].update(enabled=False, reward_enabled=False, imitation_enabled=False)
        config_path = branch_dir / 'experiment.yaml'
        config_path.write_text(yaml.safe_dump(current, sort_keys=False))
        configs[branch] = config_path
    evaluation_cfg = deepcopy(cfg)
    evaluation_cfg['training_teacher'].update(enabled=False, reward_enabled=False, imitation_enabled=False)
    evaluation_config = output / 'evaluation_without_teacher.yaml'
    evaluation_config.write_text(yaml.safe_dump(evaluation_cfg, sort_keys=False))
    snapshot = output / 'source_snapshot'
    files = list((ROOT / 'training/racer_rmappo').rglob('*.py'))
    files += list((ROOT / 'training/racer_rmappo/su17').glob('*.yaml'))
    files += [ROOT / 'training/racer_rmappo/su17/SOURCE.json']
    files += [ROOT / 'training/scripts' / name for name in (
        'run_viewpoint_teacher_matched.py', 'train_velocity_exploration.py',
        'evaluate_velocity_exploration.py', 'run_navrl_isaac_python.sh',
        'plot_velocity_reward_breakdown.py', 'plot_velocity_exploration_training.py')]
    files += [ROOT / 'configs' / name for name in (
        'isaac_single.yaml', 'planned_site_preview.yaml', 'exploration_v3_vehicle.yaml')]
    manifest = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[str(relative)] = sha(path)
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    frozen = {str(output / name): sha(output / name) for name in PROTOCOL_FILES}
    frozen.update({str(path): sha(path) for path in (*configs.values(), evaluation_config, source,
                                                    args.teacher_validation_report.resolve())})
    (output / 'protocol_manifest.json').write_text(json.dumps(frozen, indent=2) + '\n')
    state_path = output / 'experiment_state.json'
    state = dict(status='running', phase='starting', pid=os.getpid(), jobs=[],
                 started_at=datetime.now(timezone.utc).isoformat(), source_checkpoint=str(source),
                 source_checkpoint_sha256=sha(source), teacher_validation=receipt,
                 branches=['guided', 'baseline'], additional_updates_per_branch=args.additional_updates,
                 additional_agent_transitions_per_branch=increment, target_update=target_update,
                 target_agent_transitions=target_transitions, worlds=worlds, agents_per_world=agents,
                 train_layout_seed=20261017, evaluation_layout_seeds=[20261020, 20261021],
                 evaluation_has_teacher=False, automatic_budget_extension=False)

    def write():
        temporary = state_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    def unchanged():
        return (all(sha(ROOT / name) == digest for name, digest in manifest.items()) and
                all(sha(name) == digest for name, digest in frozen.items()))

    def run(name, command):
        if not unchanged():
            raise RuntimeError('experiment source, protocol, config or input changed')
        log_path = output / (name + '.log')
        with log_path.open('w') as log:
            child = subprocess.Popen([str(c) for c in command], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT)
            state.update(phase=name, child_pid=child.pid)
            state['jobs'].append(dict(name=name, pid=child.pid, log=str(log_path),
                                      command=[str(c) for c in command], started_at=datetime.now(timezone.utc).isoformat()))
            write()
            code = child.wait()
        state['jobs'][-1].update(exit_code=code, finished_at=datetime.now(timezone.utc).isoformat())
        write()
        if code:
            raise RuntimeError(f'{name} exited {code}: {log_path}')
        if not unchanged():
            raise RuntimeError('input changed while the job was running; results require audit')

    def evaluate(name, checkpoint, destination, seed):
        run(name, [WRAPPER, ROOT / 'training/scripts/evaluate_velocity_exploration.py',
                   '--config', evaluation_config, '--isaac-config', snapshot / 'configs/isaac_single.yaml',
                   '--checkpoint', checkpoint, '--num-worlds', 8, '--steps', 2400,
                   '--seed', 0, '--layout-seed', seed, '--output', destination])
        if not json.loads(destination.read_text()).get('passed'):
            raise RuntimeError(f'evaluation did not complete: {destination}')

    write()
    try:
        evaluate('starting_checkpoint_240s', source, output / 'starting_checkpoint_240s.json', 20261020)
        branch_verifications = {}
        for branch in state['branches']:
            folder = output / branch
            command = [WRAPPER, ROOT / 'training/scripts/train_velocity_exploration.py',
                       '--config', configs[branch], '--resume', source, '--num-worlds', worlds,
                       '--max-updates', args.additional_updates, '--layout-seed', 20261017,
                       '--output-dir', folder / 'train', '--record-diagnostics']
            if branch == 'guided':
                command += ['--teacher-validation-report', args.teacher_validation_report.resolve()]
            run(branch + '_train', command)
            start = torch.load(folder / 'train/checkpoint_start.pt', map_location='cpu', weights_only=True)
            checks = {key: exact_equal(initial[key], start[key]) for key in (
                'actor', 'critic', 'optimizer', 'update_index', 'agent_transitions',
                'teacher_origin_agent_transitions', 'flight_model_contract')}
            end = json.loads((folder / 'train/completed.json').read_text())
            metrics = [json.loads(line) for line in (folder / 'train/metrics.jsonl').read_text().splitlines()]
            checks.update(exact_update_budget=len(metrics) == args.additional_updates and end['updates'] == target_update,
                          exact_transition_budget=end['agent_transitions'] == target_transitions,
                          training_completed=end['passed'])
            branch_verifications[branch] = checks
            (folder / 'continuation_verification.json').write_text(json.dumps(checks, indent=2) + '\n')
            if not all(checks.values()):
                raise RuntimeError(f'{branch} continuation verification failed')
            for seed in state['evaluation_layout_seeds']:
                evaluate(f'{branch}_eval_{seed}', folder / 'train/checkpoint_final.pt',
                         folder / f'evaluation_{seed}_240s.json', seed)
            os.environ.setdefault('MPLCONFIGDIR', '/tmp/racer_viewpoint_matched_mpl')
            os.environ.setdefault('MPLBACKEND', 'Agg')
            for label, script in (('reward_breakdown', 'plot_velocity_reward_breakdown.py'),
                                  ('training', 'plot_velocity_exploration_training.py')):
                run(f'{branch}_{label}_plot', ['/home/lww4090/anaconda3/bin/python',
                    ROOT / 'training/scripts' / script, folder / 'train/metrics.jsonl',
                    '--output', folder / 'figures' / (label + '.png')])
        results = {}
        for seed in state['evaluation_layout_seeds']:
            results[str(seed)] = comparison(*[json.loads((output / branch /
                f'evaluation_{seed}_240s.json').read_text()) for branch in ('baseline', 'guided')])
        summary = dict(technical_pipeline_passed=True, source_unchanged=unchanged(),
                       continuation_verification=branch_verifications, evaluations=results,
                       eligible_for_larger_budget=all(r['eligible_for_larger_budget'] for r in results.values()),
                       interpretation='Matched continuation from a checkpoint already guided for two updates. '
                       'One training seed and two held-out layout pools; not a from-scratch or factorial ablation study. '
                       'All evaluation uses PPO alone, without teacher labels, paths or added teacher reward.')
        (output / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
        state.update(status='completed', phase='completed', source_unchanged=unchanged(),
                     eligible_for_larger_budget=summary['eligible_for_larger_budget'])
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at'] = datetime.now(timezone.utc).isoformat()
        write()
    return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
