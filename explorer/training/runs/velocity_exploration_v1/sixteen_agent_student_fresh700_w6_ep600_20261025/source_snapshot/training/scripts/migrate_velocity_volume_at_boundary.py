#!/usr/bin/env python3
"""Wait for the saved legacy boundary, then launch the frozen 3D continuation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_velocity_duration_probe_at_boundary import driver_alive, owns_marker, release_marker
from run_velocity_periodic_training import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-run', type=Path, required=True)
    parser.add_argument('--new-run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--boundary-update', type=int, default=400)
    args = parser.parse_args()
    old, output = args.legacy_run.resolve(), args.new_run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'migration_state.json'
    if state_path.exists():
        parser.error('migration already exists')
    request = json.loads((old / 'volume_migration_request.json').read_text())
    token = request['new_marker']['owner']
    marker = old / 'STOP_AFTER_SEGMENT'
    old_state = json.loads((old / 'progress.json').read_text())
    state = dict(status='waiting_for_legacy_checkpoint', boundary_update=args.boundary_update,
                 source_metric='horizontal_columns_v1', target_metric='explorable_free_volume_v1',
                 old_driver_pid=old_state['pid'], original_total_user_updates=10000,
                 old_updates_preserved=args.boundary_update, remaining_updates=10000-args.boundary_update,
                 new_run=str(output), old_run=str(old), started_at=datetime.now(timezone.utc).isoformat())
    write_json(state_path, state)
    try:
        while True:
            if not owns_marker(marker, token):
                raise RuntimeError('migration marker changed; preserve operator intent and do not launch')
            current = json.loads((old / 'progress.json').read_text())
            if current['status'] == 'failed':
                raise RuntimeError('legacy training failed; retain checkpoints for inspection')
            if current['status'] != 'running' and not driver_alive(state['old_driver_pid']):
                break
            if not driver_alive(state['old_driver_pid']) and current['status'] == 'running':
                raise RuntimeError('legacy driver exited without a clean saved boundary')
            state.update(observed_legacy_update=current['completed_additional_updates'],
                         observed_phase=current['phase'], heartbeat_at=datetime.now(timezone.utc).isoformat())
            write_json(state_path,state)
            time.sleep(10)
        if current['status'] != 'stopped_by_request' or current.get('saved_additional_updates') != args.boundary_update:
            raise RuntimeError('legacy continuation did not stop at the expected saved checkpoint')
        checkpoint = Path(current['latest_checkpoint'])
        if not checkpoint.is_file():
            raise RuntimeError('saved boundary checkpoint missing')
        source_checkpoint = checkpoint
        checkpoint = output / 'checkpoint_initial_u474.pt'
        shutil.copy2(source_checkpoint, checkpoint)
        write_json(output/'initial_checkpoint_archive.json',dict(source=str(source_checkpoint),archive=str(checkpoint),
                   sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
        # Remove only our legacy marker; never resume the superseded 2D plan.
        release_marker(marker,token)
        command = [sys.executable,'-u',str(ROOT/'training/scripts/run_velocity_periodic_training.py'),
                   '--config',str(args.config.resolve()),'--checkpoint',str(checkpoint),
                   '--output-dir',str(output),'--additional-updates',str(10000-args.boundary_update),
                   '--evaluation-interval','100','--train-layout-seed','20271001','--allow-volume-transfer']
        with (output/'driver.log').open('x') as stream:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,
                                   stderr=subprocess.STDOUT,start_new_session=True)
        write_json(output/'launcher.json',dict(pid=child.pid,command=command))
        state.update(status='new_driver_launched',new_driver_pid=child.pid,source_checkpoint=str(checkpoint),
                     checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        for _ in range(60):
            progress=output/'progress.json'
            if progress.exists():
                observed=json.loads(progress.read_text())
                if observed.get('pid')==child.pid and observed.get('status')=='running':
                    state.update(status='volume_continuation_started',observed_new_phase=observed['phase'])
                    break
            if child.poll() is not None:
                raise RuntimeError('3D driver exited during startup; inspect driver.log')
            time.sleep(2)
        else:
            raise RuntimeError('3D driver startup heartbeat not observed')
    except BaseException:
        state.update(status='failed',error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at']=datetime.now(timezone.utc).isoformat()
        write_json(state_path,state)
    return int(state['status']=='failed')


if __name__=='__main__':
    raise SystemExit(main())
