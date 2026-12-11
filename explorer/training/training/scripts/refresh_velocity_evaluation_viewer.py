#!/usr/bin/env python3
"""Refresh the recorded web viewer on the CPU without touching training state."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from build_velocity_evaluation_viewer import training_rows


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def refresh(run):
    scripts = Path(__file__).resolve().parent
    work = run / 'visualization'
    work.mkdir(exist_ok=True)
    rows = training_rows(run)
    snapshot = run / 'visualization_metrics.jsonl'
    temporary = snapshot.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
    temporary.replace(snapshot)
    env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(work / 'mplcache'),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    warnings = []
    figures = run / 'figures'
    figures.mkdir(exist_ok=True)
    with (work / 'refresh.log').open('a') as log:
        if rows:
            for script, name in (
                ('plot_velocity_exploration_training.py', 'training.png'),
                ('plot_velocity_reward_breakdown.py', 'reward_breakdown.png'),
            ):
                output = figures / f'.{Path(name).stem}-refresh-{os.getpid()}.png'
                result = subprocess.run([sys.executable, str(scripts / script), str(snapshot),
                                         '--output', str(output)], env=env, stdout=log, stderr=log)
                if result.returncode:
                    warnings.append(f'{script}: exit {result.returncode}; see visualization/refresh.log')
                    continue
                output.replace(figures / name)
                sidecar = output.with_suffix('.json')
                if sidecar.is_file():
                    sidecar.replace((figures / name).with_suffix('.json'))
        result = subprocess.run([sys.executable, str(scripts / 'build_velocity_evaluation_viewer.py'),
                                 str(run), '--metrics', str(snapshot)],
                                env=env, stdout=log, stderr=log)
        if result.returncode:
            raise RuntimeError('viewer export failed; see visualization/refresh.log')
    progress = run / 'progress.json'
    state = json.loads(progress.read_text()) if progress.is_file() else {}
    receipt = dict(passed=True, pid=os.getpid(), generated_at=datetime.now(timezone.utc).isoformat(),
                   update=rows[-1]['update'] if rows else None,
                   agent_transitions=rows[-1]['agent_transitions'] if rows else None,
                   training_status=state.get('status'), warnings=warnings,
                   output=str(run / 'evaluation_web/index.html'),
                   training_state_modified=False, simulation_started=False)
    write_json(work / 'refresh_status.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--watch', action='store_true', help='refresh periodically until training stops')
    parser.add_argument('--interval', type=float, default=60.0)
    args = parser.parse_args()
    if args.interval < 10:
        parser.error('refresh interval must be at least 10 seconds')
    run = args.run.resolve()
    if not (run / 'run_manifest.json').is_file():
        parser.error('run manifest missing')
    work = run / 'visualization'
    work.mkdir(exist_ok=True)
    try:
        os.nice(10)  # Give simulation and PPO priority over optional CPU plots.
    except OSError:
        pass
    with (work / 'refresh.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('a viewer refresh process is already active for this run')
        while True:
            try:
                receipt = refresh(run)
                print(json.dumps(receipt, ensure_ascii=False), flush=True)
            except Exception as error:
                receipt = dict(passed=False, pid=os.getpid(),
                               generated_at=datetime.now(timezone.utc).isoformat(), error=str(error))
                write_json(work / 'refresh_status.json', receipt)
                print(json.dumps(receipt, ensure_ascii=False), flush=True)
                if not args.watch:
                    raise
            if not args.watch or receipt.get('training_status') in (
                'completed', 'failed', 'stopped_by_user', 'stopped_by_request', 'stopped',
            ):
                break
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
