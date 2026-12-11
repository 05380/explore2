#!/usr/bin/env python3
"""One checkpoint-boundary duration diagnostic, then resume the original budget.

Uses the long driver's existing boundary marker, never signals the live trainer
or edits frozen code. A unique marker owner prevents overriding another stop.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.velocity_coverage_diagnostics import compare_duration_reports
from racer_rmappo.velocity_long_run import aggregate_single_missions


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def owns_marker(path, token):
    try:
        return json.loads(path.read_text()).get('owner') == token
    except (OSError, ValueError):
        return False


def release_marker(path, token):
    if not owns_marker(path, token):
        raise RuntimeError('stop marker removed or changed by another operator; leave it untouched')
    path.unlink()


def driver_alive(pid):
    try:
        os.kill(pid, 0)
        # Reaped and zombie processes both have stopped executing the driver.
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.split(') ', 1)[1].split()[0] != 'Z'
    except (ProcessLookupError, FileNotFoundError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--boundary-update', type=int, required=True)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_root.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ('plan/experiment-protocol.md', 'plan/review/method-experiment-traceability.md',
                 'tables/table-schema.md', 'figures/data-manifest.md'):
        if not (output / name).is_file():
            parser.error(f'freeze protocol first: {name}')
    if (output / 'probe_state.json').exists():
        parser.error('use a new duration-probe output')
    plan = json.loads((run / 'long_run_plan.json').read_text())
    initial = json.loads((run / 'progress.json').read_text())
    interval = plan['evaluation_interval_updates']
    if (initial['status'] != 'running' or args.boundary_update % interval or
            not initial['completed_additional_updates'] < args.boundary_update < plan['additional_updates'] or
            args.seconds <= plan['episode_seconds']):
        parser.error('need a future checkpoint boundary in an active run and a longer deadline')
    marker = run / 'STOP_AFTER_SEGMENT'
    token = uuid.uuid4().hex
    state_path = output / 'probe_state.json'
    state = dict(status='waiting_for_checkpoint_boundary', pid=os.getpid(),
                 boundary_update=args.boundary_update, seconds=args.seconds, jobs=[],
                 original_run=str(run), original_driver_pid=initial['pid'], owner=token,
                 started_at=datetime.now(timezone.utc).isoformat(), resumed_training=False)
    write_json(state_path, state)
    stopped_at_our_boundary = False
    try:
        with marker.open('x') as stream:
            stream.write(json.dumps(dict(owner=token, reason='one-shot 1200s duration diagnosis',
                                         output=str(output), resume_original_budget=True)) + '\n')
        while True:
            current = json.loads((run / 'progress.json').read_text())
            if not owns_marker(marker, token):
                raise RuntimeError('marker ownership changed; abort automatic probe/resume')
            if current['status'] == 'failed':
                raise RuntimeError('long training failed before the requested boundary')
            if current['status'] != 'running' and not driver_alive(initial['pid']):
                break
            if current.get('saved_additional_updates', 0) > args.boundary_update:
                raise RuntimeError('missed the requested boundary')
            if not driver_alive(initial['pid']) and current['status'] == 'running':
                raise RuntimeError('driver exited without a clean checkpoint boundary')
            state.update(observed_training_updates=current['completed_additional_updates'],
                         observed_phase=current['phase'], heartbeat_at=datetime.now(timezone.utc).isoformat())
            write_json(state_path, state)
            time.sleep(10)
        stopped_at_our_boundary = current['status'] == 'stopped_by_request'
        if not stopped_at_our_boundary or current.get('saved_additional_updates') != args.boundary_update:
            raise RuntimeError('driver did not stop at the requested saved boundary')
        checkpoint = Path(current['latest_checkpoint'])
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        snapshot = run / 'source_snapshot'
        wrapper = snapshot / 'training/scripts/run_navrl_isaac_python.sh'
        config = run / 'evaluation.yaml'
        state.update(status='evaluating_extended_duration', checkpoint=str(checkpoint), checkpoint_sha256=digest)
        write_json(state_path, state)
        comparisons, baselines, extended = [], [], []
        for seed in plan['evaluation_layout_seeds']:
            short_path = run / 'evaluations' / f'update_{args.boundary_update:06d}' / f'map_{seed}.json'
            baseline = json.loads(short_path.read_text())
            destination = output / f'map_{seed}_{args.seconds}s.json'
            command = [str(wrapper), str(snapshot / 'training/scripts/evaluate_velocity_exploration.py'),
                       '--config', str(config), '--checkpoint', str(checkpoint), '--num-worlds', '1',
                       '--single-mission', '--steps', str(round(args.seconds * plan['config']['timing']['policy_hz'])),
                       '--episode-seconds', str(args.seconds), '--layout-seed', str(seed), '--seed', '0',
                       '--output', str(destination)]
            with destination.with_suffix('.log').open('w') as stream:
                child = subprocess.Popen(command, cwd=snapshot, stdout=stream, stderr=subprocess.STDOUT)
                job = dict(layout_seed=seed, pid=child.pid, report=str(destination), command=command)
                state['jobs'].append(job)
                state['child_pid'] = child.pid
                write_json(state_path, state)
                code = child.wait()
            job['exit_code'] = code
            state.pop('child_pid', None)
            write_json(state_path, state)
            if code:
                raise RuntimeError(f'extended evaluation failed for map {seed}; original training will resume')
            long = json.loads(destination.read_text())
            comparison = compare_duration_reports(baseline, long)
            if not comparison['prefix_passed']:
                raise RuntimeError('common trajectory prefix differs; do not attribute gain to additional time')
            comparison.update(layout_seed=seed, short_report=str(short_path), long_report=str(destination),
                              short_mission=baseline['mission'], long_mission=long['mission'])
            comparisons.append(comparison)
            baselines.append(baseline)
            extended.append(long)
            write_json(output / 'comparison.json', dict(passed=False, comparisons=comparisons))
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise RuntimeError('checkpoint changed during duration diagnosis')
        write_json(output / 'comparison.json', dict(passed=True, checkpoint=str(checkpoint),
            checkpoint_sha256=digest, durations_s=[plan['episode_seconds'], args.seconds],
            short_summary=aggregate_single_missions(baselines), long_summary=aggregate_single_missions(extended),
            comparisons=comparisons,
            definition='Same deterministic model/map and verified shared prefix; first mission only; collision remains failure.'))
        state['status'] = 'diagnosis_completed'
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        # A failed diagnostic must not silently abandon an otherwise healthy long run.
        if owns_marker(marker, token):
            release_marker(marker, token)
            if stopped_at_our_boundary:
                command = json.loads((run / 'launcher.json').read_text())['command'] + ['--resume-run']
                command[2] = str(run / 'source_snapshot/training/scripts/run_velocity_periodic_training.py')
                with (run / 'driver_resume_after_duration_probe.log').open('x') as stream:
                    resumed = subprocess.Popen(command, cwd=run / 'source_snapshot', stdin=subprocess.DEVNULL,
                                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                write_json(output / 'resume_launcher.json', dict(pid=resumed.pid, command=command))
                state.update(resume_process_launched=True, resumed_driver_pid=resumed.pid)
                for _ in range(30):
                    observed = json.loads((run / 'progress.json').read_text())
                    if observed.get('pid') == resumed.pid and observed.get('status') == 'running':
                        state.update(resumed_training=True,
                            resume_note='original unchanged 10000-update plan resumed with --resume-run')
                        break
                    if resumed.poll() is not None:
                        break
                    time.sleep(2)
                if not state['resumed_training']:
                    state.update(status='failed', resume_error='resume launch did not produce a healthy driver; inspect resume log')
        state['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(state_path, state)
    return int(state['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
