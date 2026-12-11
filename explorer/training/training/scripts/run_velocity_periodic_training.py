#!/usr/bin/env python3
"""Finite long training with serial single-mission evaluations on the same GPU.

New runs can pause resident training worlds during evaluation and resume the
same episodes/GRU. Legacy experiments retain their explicit restart protocol.
The run uses its own frozen code, so later workspace edits cannot alter it.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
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
from racer_rmappo.velocity_long_run import (
    aggregate_single_missions, segment_budget, initialize_fresh_checkpoint, checkpoint_rank,
)
from racer_rmappo.evaluation_startup import NativeChildFailure,run_evaluation_with_startup_retry,startup_retry_settings

PROTOCOL_FILES = ('plan/experiment-protocol.md', 'plan/review/method-experiment-traceability.md',
                  'tables/table-schema.md', 'figures/data-manifest.md')


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def freeze(output):
    snapshot = output / 'source_snapshot'
    for folder in ('training/racer_rmappo', 'training/scripts', 'configs', 'third_party/OmniDrones'):
        shutil.copytree(ROOT / folder, snapshot / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git', 'runs', 'wandb'))
    manifest = {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob('*') if p.is_file()}
    write_json(output / 'source_manifest.json', manifest)
    return snapshot


def source_matches(output):
    snapshot = output / 'source_snapshot'
    return all(sha(snapshot / path) == digest
               for path, digest in json.loads((output / 'source_manifest.json').read_text()).items())


def main():
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    initial = parser.add_mutually_exclusive_group(required=True)
    initial.add_argument('--checkpoint', type=Path)
    initial.add_argument('--fresh', action='store_true', help='random networks and empty Adam at u0, without old weights')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--additional-updates', type=int, default=10000)
    parser.add_argument('--evaluation-interval', type=int, default=None)
    parser.add_argument('--evaluation-layout-seeds', type=int, nargs='+', default=[20261020, 20261021, 20261022])
    parser.add_argument('--train-layout-seed', type=int, default=20261100)
    parser.add_argument('--resume-run', action='store_true', help='resume at a completed train/evaluation boundary')
    parser.add_argument('--allow-volume-transfer', action='store_true', help='explicit legacy-to-volume policy feature transfer')
    parser.add_argument('--skip-training-if-baseline-success', action='store_true',
                        help='retain the baseline and skip optimizer updates if every validation mission succeeds')
    parser.add_argument('--skip-initial-evaluation', action='store_true',
                        help='retain the initial checkpoint but start training before the first periodic evaluation')
    args = parser.parse_args()
    if args.skip_initial_evaluation and args.skip_training_if_baseline_success:
        parser.error('cannot skip the initial evaluation and use its success to skip training')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in PROTOCOL_FILES:
        if not (output / name).is_file():
            parser.error(f'freeze experiment protocol first: {name}')
    if len(set(args.evaluation_layout_seeds)) != len(args.evaluation_layout_seeds):
        parser.error('evaluation map seeds must be distinct')
    state_path = output / 'progress.json'
    if state_path.exists() and not args.resume_run:
        parser.error('run already exists; use --resume-run at a completed boundary')
    cfg = load_velocity_exploration_config(args.config)
    startup_attempts,startup_retry_seconds=startup_retry_settings(cfg['training'])
    if args.evaluation_interval is None:
        args.evaluation_interval = int(cfg['training']['evaluation_interval_updates'])
    resident = cfg['training'].get('evaluation_continuation') == 'pause_resident_worlds'
    if resident and args.resume_run:
        parser.error('resident simulation state cannot be restored after process exit; prepare an explicit recovery run')
    if args.fresh:
        if args.allow_volume_transfer:
            parser.error('fresh training cannot transfer a previous policy')
        fresh = output / 'checkpoint_initial_fresh.pt'
        if not args.resume_run:
            from racer_rmappo.flight_model import flight_model_contract
            isaac = yaml.safe_load((ROOT / 'configs/isaac_single.yaml').read_text())
            initialize_fresh_checkpoint(cfg, fresh, flight_model_contract(isaac))
        if not fresh.is_file():
            parser.error('fresh initialization receipt missing')
        args.checkpoint = fresh
    original = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if args.fresh and (original['update_index'] != 0 or original['agent_transitions'] != 0 or original['optimizer']['state']):
        parser.error('fresh initialization must have zero counters and empty Adam')
    offset = int(cfg['training'].get('long_run_offset_updates', 0))
    worlds, agents, steps = cfg['parallelism']['initial_worlds'], cfg['scenario']['agents_per_world'], cfg['ppo']['num_steps']
    target = float(cfg['mapping'].get('team_completion_coverage', .9))
    if target not in (.9, .95) or cfg['training_teacher'].get('enabled'):
        parser.error('formal run requires explicit 90% or 95% completion and disabled teacher')
    if args.fresh and offset:
        parser.error('fresh training starts at L0, without a previous-run offset')
    if cfg['training']['evaluation_interval_updates'] != args.evaluation_interval:
        parser.error('config/driver evaluation intervals differ')
    if resident and cfg['training']['checkpoint_interval_updates'] != args.evaluation_interval:
        parser.error('resident checkpoints and evaluations must use the same interval')
    if resident and original['update_index'] % args.evaluation_interval:
        parser.error('resident initialization must be on an evaluation boundary')
    segments = segment_budget(original['update_index'], original['agent_transitions'],
                              args.additional_updates, args.evaluation_interval, worlds, agents, steps)
    if cfg['training']['total_agent_transitions'] != segments[-1]['agent_transitions']:
        parser.error('config transition budget must exactly match initial checkpoint plus added updates')
    schedule = cfg['ppo']['long_run_schedule']
    if (schedule['origin_update'] + offset != original['update_index'] or
            schedule['origin_update'] + schedule['total_updates'] != segments[-1]['global_update']):
        parser.error('learning-rate schedule does not match the requested continuation')
    plan = dict(origin_update=original['update_index'], origin_agent_transitions=original['agent_transitions'],
                long_run_offset_updates=offset, target_total_user_updates=offset+args.additional_updates,
                allow_volume_transfer=args.allow_volume_transfer,
                source_checkpoint=str(args.checkpoint.resolve()), source_checkpoint_sha256=sha(args.checkpoint),
                additional_updates=args.additional_updates, evaluation_interval_updates=args.evaluation_interval,
                evaluation_layout_seeds=args.evaluation_layout_seeds, train_layout_seed=args.train_layout_seed,
                target_update=segments[-1]['global_update'], target_agent_transitions=segments[-1]['agent_transitions'],
                agent_transitions_per_update=worlds * agents * steps, world_transitions_per_update=worlds * steps,
                worlds=worlds, agents_per_world=agents, episode_seconds=cfg['timing']['episode_seconds'],
                simulator_continuation=('pause resident worlds; preserve physics/map/episode/GRU across serial evaluation'
                    if resident else 'restart every evaluation boundary; reset partial episodes and GRU, preserve Adam/networks/counters'),
                initialization='fresh' if args.fresh else 'checkpoint', target_coverage=target,
                evaluation=f'serial one-world first-mission tests; deterministic; {target:.0%} primary coverage and zero collision/bounds',
                coverage_metric=cfg['mapping'].get('evaluation_coverage_metric', 'horizontal_columns_v1'),
                evaluation_depth_backend=('Rolling MID360 radial returns with self/peer occlusion; Isaac physics'
                    if cfg.get('perception', {}).get('type') == 'mid360_lidar_v1' else
                    'Warp static scene mesh with Isaac physics; RTX parity not yet validated'),
                automatic_budget_extension=False, config=cfg)
    if args.skip_training_if_baseline_success:
        plan['skip_training_if_baseline_success'] = True
    if args.skip_initial_evaluation:
        plan['skip_initial_evaluation'] = True
    if args.resume_run:
        if json.loads((output / 'long_run_plan.json').read_text()) != plan:
            parser.error('resumed long-run plan differs')
        state = json.loads(state_path.read_text())
        state.update(status='running', pid=os.getpid(), resumed_at=utc())
        snapshot = output / 'source_snapshot'
    else:
        snapshot = freeze(output)
        write_json(output / 'long_run_plan.json', plan)
        write_json(output / 'run_manifest.json', dict(schema='velocity_periodic_training_v1',
                   config=cfg, worlds=worlds, agents_per_world=agents,
                   source_checkpoint=str(args.checkpoint.resolve())))
        write_json(output / 'protocol_manifest.json', {name: sha(output / name) for name in PROTOCOL_FILES})
        state = dict(status='running', pid=os.getpid(), started_at=utc(), phase='starting',
                     completed_additional_updates=offset, latest_global_update=original['update_index'],
                     latest_agent_transitions=original['agent_transitions'], latest_checkpoint=str(args.checkpoint.resolve()),
                     saved_additional_updates=offset,
                     target_additional_updates=offset+args.additional_updates, evaluation_interval_updates=args.evaluation_interval,
                     jobs=[], evaluation_count=0)
    wrapper = snapshot / 'training/scripts/run_navrl_isaac_python.sh'
    evaluation_cfg = output / 'evaluation.yaml'
    if not evaluation_cfg.exists():
        evaluation_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    canonical_rows = {}
    metrics_path = output / 'training_metrics.jsonl'
    if metrics_path.exists():
        canonical_rows = {r['update']: r for r in (json.loads(line) for line in metrics_path.read_text().splitlines())}
    eval_path = output / 'evaluation_metrics.jsonl'
    eval_rows = [] if not eval_path.exists() else [json.loads(line) for line in eval_path.read_text().splitlines()]

    def write():
        state['heartbeat_at'] = utc()
        write_json(state_path, state)

    def ingest(path, segment):
        if not path.is_file():
            return
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # writer may be in the middle of the last line
            update = row['update']
            if update in canonical_rows:
                continue
            row.update(long_run_update=update - plan['origin_update'] + offset,
                       recorded_at=utc(), segment_end=segment['end']+offset)
            with metrics_path.open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            canonical_rows[update] = row
            state.update(completed_additional_updates=row['long_run_update'], latest_global_update=update,
                         latest_agent_transitions=row['agent_transitions'], latest_training_metrics=row)

    def run(name, command, *, metric_file=None, segment=None, handle_evaluations=False):
        if shutil.disk_usage(output).free < 15 * 1024 ** 3:
            raise RuntimeError('less than 15 GiB free; stopping at the current saved checkpoint')
        log_path = output / (name + '.log')
        with log_path.open('w') as stream:
            child = subprocess.Popen([str(v) for v in command], cwd=snapshot, stdout=stream, stderr=subprocess.STDOUT)
            state.update(phase=name, child_pid=child.pid, current_log=str(log_path))
            job = dict(name=name, pid=child.pid, started_at=utc(), log=str(log_path), command=[str(v) for v in command])
            state['jobs'].append(job)
            write()
            while child.poll() is None:
                if metric_file:
                    ingest(metric_file, segment)
                if handle_evaluations:
                    request_path = output / 'evaluation_sync/request.json'
                    if request_path.exists():
                        request = json.loads(request_path.read_text())
                        update = int(request['update'])
                        response = output / 'evaluation_sync' / f'response_{update:06d}.json'
                        if not response.exists():
                            checkpoint = Path(request['checkpoint']).resolve()
                            if (not checkpoint.is_relative_to(output / 'resident_train') or
                                    update <= plan['origin_update'] or update > plan['target_update'] or
                                    (update-plan['origin_update']) % args.evaluation_interval):
                                raise RuntimeError('invalid resident evaluation request')
                            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                            if saved['update_index'] != update:
                                raise RuntimeError('resident checkpoint/request counter differs')
                            state.update(latest_checkpoint=str(checkpoint),
                                         saved_additional_updates=update-plan['origin_update']+offset)
                            write_json(output / 'latest_checkpoint.json', dict(checkpoint=str(checkpoint),
                                long_run_update=update-plan['origin_update']+offset, global_update=update))
                            try:
                                evaluate(checkpoint, update-plan['origin_update'])
                            except BaseException:
                                write_json(response, dict(passed=False, error=traceback.format_exc()))
                                # Let the trainer record its failure and close Isaac before exiting.
                                child.wait(timeout=180)
                                raise
                            write_json(response, dict(passed=True, stop=(output / 'STOP_AFTER_SEGMENT').exists()))
                            state.update(phase=name, child_pid=child.pid, current_log=str(log_path))
                write()
                time.sleep(5)
            if metric_file:
                ingest(metric_file, segment)
            job.update(exit_code=child.returncode, finished_at=utc())
            state.pop('child_pid', None)
            write()
        if child.returncode:
            raise NativeChildFailure(name,child.returncode,log_path)

    def evaluate(checkpoint, added):
        added += offset
        existing = next((row for row in eval_rows if row['long_run_update'] == added), None)
        if existing:
            return
        reports = []
        if not source_matches(output):
            raise RuntimeError('frozen source changed before evaluation')
        for seed in args.evaluation_layout_seeds:
            dest = output / 'evaluations' / f'update_{added:06d}' / f'map_{seed}.json'
            if not dest.exists():
                command = [wrapper, snapshot / 'training/scripts/evaluate_velocity_exploration.py',
                    '--config', evaluation_cfg, '--checkpoint', checkpoint, '--num-worlds', 1, '--single-mission',
                    '--steps', cfg['timing']['episode_steps'], '--layout-seed', seed, '--seed', 0, '--output', dest]
                if args.allow_volume_transfer:
                    command.append('--allow-volume-transfer')
                def note_startup_retry(event):
                    event['recorded_at']=utc()
                    with (output/'evaluation_startup_retries.jsonl').open('a') as stream:
                        stream.write(json.dumps(event)+'\n')
                    state['latest_evaluation_startup_retry']=event
                    write()
                run_evaluation_with_startup_retry(run,f'eval_{added:06d}_{seed}',command,dest,
                    attempts=startup_attempts,retry_seconds=startup_retry_seconds,
                    on_retry=note_startup_retry)
            report = json.loads(dest.read_text())
            if not report.get('passed') or Path(report['checkpoint']).resolve() != checkpoint.resolve():
                raise RuntimeError(f'invalid periodic evaluation: {dest}')
            reports.append(report)
            if cfg['training'].get('evaluation_render_trajectories', False):
                media = output / 'media' / f'update_{added:06d}' / f'map_{seed}'
                if not (media / 'media_manifest.json').exists():
                    media.mkdir(parents=True, exist_ok=True)
                    environment = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/racer_periodic_media',
                                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                    with (media / 'render.log').open('w') as stream:
                        code = subprocess.call(['/home/lww4090/anaconda3/envs/NavRL/bin/python',
                            str(snapshot / 'training/scripts/render_velocity_evaluation.py'), str(dest),
                            '--output-dir', str(media)], cwd=snapshot, env=environment,
                            stdout=stream, stderr=subprocess.STDOUT)
                    if code:
                        state['plot_warning'] = f'trajectory plots failed for {dest}; raw trajectory retained'
        aggregate = aggregate_single_missions(reports, expected_target=target)
        row = dict(long_run_update=added, global_update=reports[0]['checkpoint_update'],
                   agent_transitions=reports[0]['checkpoint_agent_transitions'], checkpoint=str(checkpoint),
                   recorded_at=utc(), target_coverage=target, **aggregate,
                   reports=[str(output / 'evaluations' / f'update_{added:06d}' / f'map_{s}.json')
                            for s in args.evaluation_layout_seeds])
        with eval_path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        eval_rows.append(row)
        scalar_keys = [k for k, v in row.items() if not isinstance(v, list)]
        with (output / 'evaluation_metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=scalar_keys)
            writer.writeheader()
            writer.writerows({k: r[k] for k in scalar_keys} for r in eval_rows)
        state.update(evaluation_count=len(eval_rows), latest_evaluation=row)
        # Safety first in checkpoint recommendation; coverage breaks safety ties.
        best = max(eval_rows, key=checkpoint_rank)
        write_json(output / 'best_checkpoint.json', best)
        warnings = []
        if row['success_rate'] < 1:
            warnings.append(f'not_all_validation_maps_reach_{target*100:g}_percent_without_collision')
        if row['peer_collision_missions']:
            warnings.append('peer_collision_present')
        if row['static_collision_missions']:
            warnings.append('static_collision_present')
        state['evaluation_warnings'] = warnings
        print(json.dumps(dict(event='evaluation', **row), ensure_ascii=False), flush=True)
        write()
        if cfg.get('evaluation', {}).get('render_fused_maps', False):
            destination = output / 'media' / f'update_{added:06d}' / 'fused_maps'
            env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/racer_fused_maps_mpl',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            with (output / 'plot.log').open('a') as stream:
                code = subprocess.call(['/home/lww4090/anaconda3/bin/python',
                    str(snapshot / 'training/scripts/visualize_fused_map_snapshots.py'), str(output),
                    '--update', str(added), '--output-dir', str(destination)], env=env,
                    stdout=stream, stderr=subprocess.STDOUT)
            if code:
                state['plot_warning'] = f'fused-map viewer exited {code}; original observed NPZ retained'
        # Existing engineering plotting scripts; raw JSONL is the source of truth.
        if metrics_path.exists():
            env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/racer_periodic_mpl')
            for script, name, data in (('plot_velocity_exploration_training.py', 'training.png', metrics_path),
                                      ('plot_velocity_reward_breakdown.py', 'reward_breakdown.png', metrics_path),
                                      ('plot_velocity_periodic_evaluation.py', 'evaluation.png', eval_path)):
                destination = output / 'figures' / name
                destination.parent.mkdir(exist_ok=True)
                with (output / 'plot.log').open('a') as stream:
                    code = subprocess.call(['/home/lww4090/anaconda3/bin/python', str(snapshot / 'training/scripts' / script),
                                            str(data), '--output', str(destination)], env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                if code:
                    state['plot_warning'] = f'{script} exited {code}; training and metrics retained'
        # Refresh the local recorded viewer after each completed map group.
        # A visualization failure must not discard metrics or interrupt PPO.
        viewer=snapshot/'training/scripts/build_velocity_evaluation_viewer.py'
        if viewer.exists():
            with (output/'plot.log').open('a') as stream:
                code=subprocess.call(['/home/lww4090/anaconda3/bin/python',str(viewer),str(output)],
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                    stdout=stream,stderr=subprocess.STDOUT)
            if code:state['viewer_warning']='local evaluation viewer export failed; raw results retained'

    write()
    try:
        if not args.skip_initial_evaluation:
            evaluate(args.checkpoint.resolve(), 0)
        if args.skip_training_if_baseline_success and state['latest_evaluation']['success_rate'] == 1.:
            state.update(status='completed', phase='baseline_success_no_training',
                         finish_reason='all_baseline_validation_missions_succeeded',
                         frozen_source_unchanged=source_matches(output))
            return 0
        previous = args.checkpoint.resolve()
        work_segments = ([dict(start=0, end=args.additional_updates, updates=args.additional_updates,
            global_update=plan['target_update'], agent_transitions=plan['target_agent_transitions'])]
            if resident else segments)
        for index, segment in enumerate(work_segments):
            if (output / 'STOP_AFTER_SEGMENT').exists():
                state.update(status='stopped_by_request', phase='checkpoint_boundary')
                break
            if not source_matches(output):
                raise RuntimeError('frozen source changed; refusing mixed-source training')
            folder = (output / 'resident' if resident else
                      output / 'segments' / f'update_{segment["end"]+offset:06d}')
            folder.mkdir(parents=True, exist_ok=True)
            config = folder / 'experiment.yaml'
            settings = deepcopy(cfg)
            train_output = output / 'resident_train' if resident else folder / 'train'
            settings['training'].update(output_dir=str(train_output), seed=cfg['training']['seed'] + index)
            if not config.exists():
                config.write_text(yaml.safe_dump(settings, sort_keys=False))
            completed = train_output / 'completed.json'
            if not completed.exists():
                if (train_output / 'metrics.jsonl').exists():
                    raise RuntimeError('partial failed segment retained; inspect its saved checkpoints before manual recovery')
                command = [wrapper, snapshot / 'training/scripts/train_velocity_exploration.py',
                    '--config', config, '--resume', previous, '--max-updates', segment['updates'],
                    '--layout-seed', args.train_layout_seed + index * 1000003,
                    '--output-dir', train_output, '--stream-diagnostics', '--save-start-checkpoint']
                if resident:
                    command.extend(['--evaluation-handshake-dir', output / 'evaluation_sync'])
                if args.allow_volume_transfer:
                    command.append('--allow-volume-transfer')
                run(f'train_{segment["end"]+offset:06d}', command,
                    metric_file=train_output / 'metrics.jsonl', segment=segment, handle_evaluations=resident)
            result = json.loads(completed.read_text())
            if resident and (output / 'STOP_AFTER_SEGMENT').exists():
                ingest(train_output / 'metrics.jsonl', segment)
                state.update(status='stopped_by_request', phase='checkpoint_boundary')
                break
            if not result['passed'] or result['updates'] != segment['global_update'] or result['agent_transitions'] != segment['agent_transitions']:
                raise RuntimeError('segment did not meet exact update/transition budget')
            ingest(train_output / 'metrics.jsonl', segment)
            previous = train_output / 'checkpoint_final.pt'
            saved = torch.load(previous, map_location='cpu', weights_only=True)
            if saved['update_index'] != segment['global_update'] or saved['agent_transitions'] != segment['agent_transitions']:
                raise RuntimeError('checkpoint counters differ from completed run')
            state.update(latest_checkpoint=str(previous), saved_additional_updates=segment['end']+offset)
            write_json(output / 'latest_checkpoint.json', dict(checkpoint=str(previous), long_run_update=segment['end']+offset, **segment))
            write()
            evaluate(previous, segment['end'])
        else:
            state.update(status='completed', phase='completed')
        state['frozen_source_unchanged'] = source_matches(output)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at'] = utc()
        write()
    return int(state['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
