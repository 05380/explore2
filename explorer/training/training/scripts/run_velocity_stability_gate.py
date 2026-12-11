#!/usr/bin/env python3
"""Wait for a clean saved boundary; run a finite, serial L500 LR comparison."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from racer_rmappo.velocity_stability_gate import (
    BRANCH_SCALES, VALIDATION_SEEDS, EXTRA_SEEDS, branch_config,
    verify_pair, verify_loaded_start, mission_summary, qualifies, saved_boundary_ready,
)
from run_velocity_periodic_training import PROTOCOL_FILES, freeze, sha, source_matches, utc, write_json
from run_velocity_duration_probe_at_boundary import driver_alive


def prepare(legacy, output, updates):
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    if (output / 'gate_state.json').exists() or (output / 'source_snapshot').exists():
        raise ValueError('choose an unused output directory')
    for name in PROTOCOL_FILES:
        if not (output / name).is_file():
            raise ValueError(f'freeze protocol first: {name}')
    source = legacy / 'segments/update_000500/train/checkpoint_final.pt'
    saved = torch.load(source, map_location='cpu', weights_only=True)
    if saved['update_index'] != 574 or saved['agent_transitions'] != 21159936:
        raise ValueError('this gate requires the reviewed L500 checkpoint')
    progress = json.loads((legacy / 'progress.json').read_text())
    marker = legacy / 'STOP_AFTER_SEGMENT'
    if not marker.is_file():
        raise ValueError('existing user-authorized boundary stop request required')
    archive = output / 'checkpoint_source_L500_u574.pt'
    shutil.copy2(source, archive)
    configs = {}
    for name, scale in BRANCH_SCALES.items():
        branch = output / name
        branch.mkdir(exist_ok=True)
        cfg = branch_config(saved['config'], scale=scale, updates=updates,
                            source_transitions=saved['agent_transitions'], output_dir=branch/'train')
        path = branch / 'experiment.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        configs[name] = load_velocity_exploration_config(path)
    verify_pair(configs)
    evaluation = deepcopy(saved['config'])
    evaluation['training']['output_dir'] = str(output / 'evaluation_unused')
    evaluation['training_teacher'].update(enabled=False, reward_enabled=False, imitation_enabled=False)
    (output / 'evaluation.yaml').write_text(yaml.safe_dump(evaluation, sort_keys=False))
    load_velocity_exploration_config(output / 'evaluation.yaml')
    cache = output / 'source_validation'
    cache.mkdir(exist_ok=True)
    cached = []
    for seed in VALIDATION_SEEDS:
        source_report = legacy / f'evaluations/update_000500/map_{seed}.json'
        report = json.loads(source_report.read_text())
        if (not report.get('passed') or report['checkpoint_update'] != saved['update_index']
                or Path(report['checkpoint']).resolve() != source.resolve()
                or report['coverage_metric'] != 'explorable_free_volume_v1'
                or report['episode_seconds'] != 1200 or not report['single_mission']):
            raise ValueError('cached L500 validation identity differs')
        destination = cache / source_report.name
        shutil.copy2(source_report, destination)
        cached.append(destination)
    initial = mission_summary([json.loads(p.read_text()) for p in cached])
    if initial['collision_missions'] or initial['out_of_bounds_missions']:
        raise ValueError('reviewed L500 baseline must be collision free')
    write_json(output / 'source_validation_summary.json', initial)
    plan = dict(schema='velocity_stability_lr_gate_v1', created_at=utc(), legacy_run=str(legacy),
                legacy_driver_pid=progress['pid'], required_stop_boundary=1000,
                stop_marker=str(marker), stop_marker_sha256=sha(marker),
                source_checkpoint=str(archive), original_checkpoint=str(source), source_checkpoint_sha256=sha(archive),
                start_update=saved['update_index'], start_agent_transitions=saved['agent_transitions'],
                updates_per_branch=updates, total_new_updates=updates*len(BRANCH_SCALES),
                original_user_budget_updates=10000, expected_updates_spent_including_gate=1000+updates*len(BRANCH_SCALES),
                automatic_long_run_resume=False, worlds=48, agents_per_world=3,
                train_seed=1, train_layout_seed=21271004, validation_seeds=list(VALIDATION_SEEDS),
                extra_map_seeds=list(EXTRA_SEEDS), episode_seconds=1200, target_coverage=.9,
                coverage_metric='explorable_free_volume_v1', lr_multipliers=BRANCH_SCALES,
                copied_source_validation=True, source_validation_summary=initial,
                extra_maps_policy='Source and qualifying branches use the same two additional full missions; never select on these maps.',
                cancellation='Create CANCEL_AFTER_JOB to prevent subsequent Isaac jobs; preserve current finite job.')
    write_json(output / 'gate_plan.json', plan)
    freeze(output)
    immutable = [archive, output/'gate_plan.json', output/'evaluation.yaml', output/'source_validation_summary.json',
                 *[output/name for name in PROTOCOL_FILES], *cached,
                 *[output/name/'experiment.yaml' for name in BRANCH_SCALES]]
    write_json(output/'protocol_manifest.json', {str(p): sha(p) for p in immutable})
    write_json(output/'gate_state.json', dict(status='prepared', phase='prepared', pid=None,
               jobs=[], started_at=None, legacy_run=str(legacy), source_checkpoint=str(archive),
               total_new_updates=plan['total_new_updates'], automatic_long_run_resume=False))
    return plan


def execute(output):
    import torch
    import yaml
    plan = json.loads((output/'gate_plan.json').read_text())
    state = json.loads((output/'gate_state.json').read_text())
    if state['status'] != 'prepared':
        raise ValueError('gate already launched; preserve existing outputs')
    state.update(status='waiting_for_boundary', phase='waiting_for_boundary', pid=os.getpid(), started_at=utc())
    state_path = output/'gate_state.json'
    source = torch.load(plan['source_checkpoint'], map_location='cpu', weights_only=True)
    configs = {name: yaml.safe_load((output/name/'experiment.yaml').read_text()) for name in BRANCH_SCALES}
    verify_pair(configs)
    frozen = json.loads((output/'protocol_manifest.json').read_text())

    def write():
        state['heartbeat_at'] = utc()
        write_json(state_path, state)

    def check():
        if (output/'CANCEL_AFTER_JOB').exists():
            raise InterruptedError('operator cancelled subsequent jobs')
        if not source_matches(output) or not all(sha(p) == value for p, value in frozen.items()):
            raise RuntimeError('frozen protocol, checkpoint or source changed')

    def run(name, command, *, metrics=None):
        check()
        if shutil.disk_usage(output).free < 15*1024**3:
            raise RuntimeError('less than 15 GiB free; no new Isaac process launched')
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
        needed = 21000 if metrics is not None else 2500
        if int(gpu.splitlines()[0].strip()) < needed:
            raise RuntimeError(f'insufficient free VRAM for {name}; do not overlap Isaac apps')
        log_path = output/(name+'.log')
        with log_path.open('x') as log:
            child = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status='running', phase=name, child_pid=child.pid, current_log=str(log_path))
            job = dict(name=name, pid=child.pid, started_at=utc(), command=[str(c) for c in command], log=str(log_path))
            state['jobs'].append(job)
            write()
            while child.poll() is None:
                if metrics is not None and metrics.exists():
                    lines = metrics.read_text().splitlines()
                    try:
                        latest = json.loads(lines[-1])
                        state['latest_training_metrics'] = {k: latest[k] for k in (
                            'update', 'agent_transitions', 'wall_seconds', 'learning_rate_used',
                            'env/collision_rate', 'env/home_coverage', 'policy/mean_body_vx_mps',
                            'policy/measured_reverse_fraction', 'policy/approx_kl', 'loss/value') if k in latest}
                        state['branch_updates_completed'] = latest['update'] - plan['start_update']
                    except (IndexError, json.JSONDecodeError):
                        pass
                write()
                time.sleep(5)
            job.update(exit_code=child.returncode, finished_at=utc())
        state.pop('child_pid', None)
        write()
        if child.returncode:
            raise RuntimeError(f'{name} exited {child.returncode}; inspect {log_path}')
        check()

    evaluation_rows = []

    def evaluate(name, checkpoint, seed, steps=12000):
        report_path = output/'evaluations'/name/f'map_{seed}.json'
        command = [ROOT/'training/scripts/run_navrl_isaac_python.sh',
                   ROOT/'training/scripts/evaluate_velocity_exploration.py',
                   '--config', output/'evaluation.yaml', '--isaac-config', ROOT/'configs/isaac_single.yaml',
                   '--checkpoint', checkpoint, '--num-worlds', 1, '--single-mission',
                   '--steps', steps, '--seed', 0, '--layout-seed', seed, '--output', report_path]
        run(name+f'_{seed}', command)
        report = json.loads(report_path.read_text())
        if (not report.get('passed') or Path(report['checkpoint']).resolve() != checkpoint.resolve()
                or report['coverage_metric'] != plan['coverage_metric']
                or report['mission']['target_coverage'] != .9):
            raise RuntimeError('evaluation identity or metric differs')
        m = report['mission']
        row = dict(group=name, layout_seed=seed, coverage=m['final_whole_map_coverage'],
                   success=m['success'], collision=m['collision'], out_of_bounds=m['out_of_bounds'],
                   reason=m['reason'], duration_s=m['duration_s'], report=str(report_path))
        evaluation_rows.append(row)
        with (output/'evaluation_metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row));writer.writeheader();writer.writerows(evaluation_rows)
        state['latest_evaluation'] = row
        write()
        return report

    try:
        write()
        deadline = time.monotonic() + 6*3600
        while True:
            check()
            marker = Path(plan['stop_marker'])
            if not marker.exists() or sha(marker) != plan['stop_marker_sha256']:
                raise RuntimeError('boundary stop request changed; do not launch a fork')
            legacy = json.loads((Path(plan['legacy_run'])/'progress.json').read_text())
            state.update(legacy_phase=legacy.get('phase'), legacy_update=legacy.get('completed_additional_updates'))
            write()
            alive = driver_alive(plan['legacy_driver_pid'])
            if saved_boundary_ready(legacy, driver_is_alive=alive, expected=plan['required_stop_boundary']):
                if not Path(legacy['latest_checkpoint']).is_file():
                    raise RuntimeError('legacy boundary checkpoint missing')
                break
            if time.monotonic() > deadline:
                raise RuntimeError('boundary wait exceeded six hours; no fork launched')
            time.sleep(10)
        state['legacy_boundary_verified_at'] = utc()
        summaries = {}
        source_extra = [evaluate('source_extra', Path(plan['source_checkpoint']), seed) for seed in EXTRA_SEEDS]
        write_json(output/'source_extra_summary.json', mission_summary(source_extra))
        for name in BRANCH_SCALES:
            branch = output/name
            state['branch'] = name
            train = branch/'train'
            run(name+'_training', [ROOT/'training/scripts/run_navrl_isaac_python.sh',
                ROOT/'training/scripts/train_velocity_exploration.py', '--config', branch/'experiment.yaml',
                '--resume', plan['source_checkpoint'], '--max-updates', plan['updates_per_branch'],
                '--layout-seed', plan['train_layout_seed'], '--output-dir', train,
                '--stream-diagnostics', '--save-start-checkpoint'], metrics=train/'metrics.jsonl')
            actual = torch.load(train/'checkpoint_start.pt', map_location='cpu', weights_only=True)
            checks = verify_loaded_start(source, actual, configs[name])
            write_json(branch/'start_identity.json', checks)
            final = torch.load(train/'checkpoint_final.pt', map_location='cpu', weights_only=True)
            rows = [json.loads(line) for line in (train/'metrics.jsonl').read_text().splitlines()]
            expected = plan['start_update'] + plan['updates_per_branch']
            expected_transitions = configs[name]['training']['total_agent_transitions']
            if (final['update_index'] != expected or final['agent_transitions'] != expected_transitions
                    or len(rows) != plan['updates_per_branch']
                    or [r['update'] for r in rows] != list(range(plan['start_update']+1, expected+1))):
                raise RuntimeError('finite branch update/transition budget differs')
            checkpoint = train/'checkpoint_final.pt'
            short = [evaluate(name+'_launch60s', checkpoint, seed, 600) for seed in VALIDATION_SEEDS]
            early_safe = all(not r['mission']['collision'] and not r['mission']['out_of_bounds'] for r in short)
            result = dict(start_identity=checks, updates=plan['updates_per_branch'],
                          checkpoint=str(checkpoint), launch_safety_passed=early_safe,
                          qualifies_for_more_training=False, extra_maps_passed=False)
            if early_safe:
                reports = [evaluate(name+'_validation', checkpoint, seed) for seed in VALIDATION_SEEDS]
                summary = mission_summary(reports)
                result['validation'] = summary
                result['qualifies_for_more_training'] = qualifies(summary, plan['source_validation_summary'])
                if result['qualifies_for_more_training']:
                    extra = [evaluate(name+'_extra', checkpoint, seed) for seed in EXTRA_SEEDS]
                    extra_summary = mission_summary(extra)
                    result['extra'] = extra_summary
                    result['extra_maps_passed'] = qualifies(extra_summary, mission_summary(source_extra))
            else:
                result['full_evaluation_skipped'] = 'new start-up collision; preserve data and reject this branch'
            summaries[name] = result
            write_json(branch/'review.json', result)
            plot_env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/racer_stability_gate_mpl')
            for script, filename in [('plot_velocity_exploration_training.py','training.png'),
                                     ('plot_velocity_reward_breakdown.py','reward_breakdown.png')]:
                (branch/'figures').mkdir(exist_ok=True)
                with (output/'plot.log').open('a') as log:
                    code = subprocess.call(['/home/lww4090/anaconda3/bin/python', str(ROOT/'training/scripts'/script),
                        str(train/'metrics.jsonl'), '--output', str(branch/'figures'/filename)],
                        env=plot_env, stdout=log, stderr=subprocess.STDOUT)
                if code: state['plot_warning'] = f'{name}/{script} exited {code}'
            state['branch_results'] = summaries
            write()
        comparison = dict(branches=summaries, source=plan['source_validation_summary'],
                          learning_rate_only_comparison=verify_pair(configs), frozen_source_unchanged=source_matches(output),
                          total_new_updates=plan['total_new_updates'], automatic_long_run_resume=False,
                          interpretation='One paired training seed, five fixed evaluation layouts. A pass warrants another controlled gate, not a claim of convergence or guaranteed collision-free deployment.')
        write_json(output/'comparison.json', comparison)
        state.update(status='completed', phase='review_complete', comparison=str(output/'comparison.json'))
    except InterruptedError as exc:
        state.update(status='cancelled', error=str(exc))
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at'] = utc()
        write()
    return 0 if state['status'] in {'completed', 'cancelled'} else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-run', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=20)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run-prepared', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not args.run_prepared:
        if args.legacy_run is None:
            parser.error('--legacy-run required when preparing')
        prepare(args.legacy_run.resolve(), output, args.updates)
    if args.prepare_only:
        print(json.dumps(dict(status='prepared', output=str(output))))
        return 0
    if ROOT != output/'source_snapshot':
        parser.error('execute the prepared coordinator from its frozen source_snapshot')
    return execute(output)


if __name__ == '__main__':
    raise SystemExit(main())
