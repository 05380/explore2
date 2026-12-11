#!/usr/bin/env python3
"""Evaluate a frozen velocity policy on new layouts and a longer deadline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_viewpoint_teacher_matched import sha


def summarize_report(path):
    report = json.loads(Path(path).read_text())
    diagnostic = report['coverage_diagnostics']
    final = np.asarray(diagnostic['final_measurement']['whole_map_coverage'])
    continuous = [world for world in range(report['worlds']) if not any(
        event['world'] == world and event['global_step'] < report['steps']
        for event in diagnostic['episode_ends'])]
    positions = np.asarray([row['positions'] for row in report['trajectory_samples']])
    edge = np.abs(positions[..., :2]).max(axis=-1) > 70.
    collisions = []
    for event in report['collision_events']:
        moment = (event['step'] + 1) / 10.
        episode = next((end['episode_id'] for end in diagnostic['episode_ends']
                        if end['world'] == event['world'] and end['global_step'] == event['step'] + 1), None)
        for slot, agent in enumerate(event['agents']):
            trace = [dict(time_s=row['time_s'],
                          body_vx_mps=row['body_velocity_local_mps'][event['world']][agent][0],
                          forward_command_mps=row['command_body_velocity_mps'][event['world']][agent][0],
                          minimum_depth_m=row['minimum_depth_m'][event['world']][agent],
                          static_clearance_m=row['obstacle_clearance_m'][event['world']][agent])
                     for row in report['trajectory_samples']
                     if moment - 10 <= row['time_s'] <= moment and
                     row['episode_ids'][event['world']] == episode]
            collisions.append(dict(world=event['world'], agent=agent, episode=episode, time_s=moment,
                                   event_speed_mps=float(np.linalg.norm(event['velocities_mps'][slot])),
                                   event=event, preceding_10s=trace))
    maps = np.load(diagnostic['map_snapshots'])
    resolution, origin = float(maps['resolution_m']), maps['origin_xyz_m']
    shape = maps['region_ids'].shape
    yy, xx = np.meshgrid(origin[1] + (np.arange(shape[0]) + .5) * resolution,
                         origin[0] + (np.arange(shape[1]) + .5) * resolution, indexing='ij')
    radius = np.hypot(xx, yy)
    last = {item['world']: item for item in diagnostic['snapshot_metadata']}
    rings = []
    for lower, upper in ((0., 25.), (25., 50.), (50., float('inf'))):
        mask = (radius >= lower) & (radius < upper)
        values = [float(maps[last[world]['key'] + '_known'][mask].mean()) for world in range(report['worlds'])]
        rings.append(dict(lower_radius_m=lower, upper_radius_m=upper if np.isfinite(upper) else None,
                          known_fraction_per_world=values, mean_known_fraction=float(np.mean(values))))
    maps.close()
    return dict(report=str(Path(path).resolve()), metrics=report['metrics'],
                per_agent=report['per_agent_metrics'], final_whole_map_coverage_per_world=final.tolist(),
                final_whole_map_coverage_mean=float(final.mean()), continuous_first_episode_worlds=continuous,
                continuous_first_episode_final_coverage_mean=float(final[continuous].mean()) if continuous else None,
                sampled_edge_fraction=float(edge.mean()), sampled_edge_fraction_per_agent=edge.mean((0, 1)).tolist(),
                radial_coverage=rings, collisions=collisions,
                limitations='Edge statistics use one-second trajectory samples. Minimum depth is the minimum of the full image, '
                'not necessarily forward braking distance. Final/radial coverage is the current episode map after any resets; '
                'XY-known columns do not establish full 3D coverage or traversability.')


def main():
    from racer_rmappo.velocity_coverage_diagnostics import compare_duration_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output_dir.resolve()
    if (output / 'audit_state.json').exists():
        parser.error('use a new output directory')
    protocol_names = ('plan/experiment-protocol.md', 'plan/review/method-experiment-traceability.md',
                      'tables/table-schema.md', 'figures/data-manifest.md')
    for name in protocol_names:
        if not (output / name).is_file():
            parser.error('freeze protocol first: ' + name)
    checkpoint = source / 'segment_001/train/checkpoint_final.pt'
    config = source / 'evaluation_without_teacher.yaml'
    import yaml
    cfg = yaml.safe_load(config.read_text())
    if cfg.get('training_teacher', {}).get('enabled', False):
        parser.error('evaluation teacher must be disabled')
    old = [source / f'segment_001/evaluation_{seed}_240s.json' for seed in (20261020, 20261021)]
    for path in old:
        original = json.loads(path.read_text())
        if not original.get('passed') or original['checkpoint'] != str(checkpoint):
            parser.error('matching completed reference evaluations required')
    snapshot = output / 'source_snapshot'
    files = list((ROOT / 'training/racer_rmappo').rglob('*.py'))
    files += list((ROOT / 'training/racer_rmappo/su17').glob('*.yaml'))
    files += [ROOT / 'training/racer_rmappo/su17/SOURCE.json']
    files += [ROOT / 'training/scripts' / name for name in (
        'run_velocity_generalization_audit.py', 'run_viewpoint_teacher_matched.py',
        'evaluate_velocity_exploration.py', 'plot_velocity_coverage.py', 'run_navrl_isaac_python.sh')]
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
    frozen = {str(path): sha(path) for path in [checkpoint, config, *old,
              *[output / name for name in protocol_names]]}
    (output / 'protocol_manifest.json').write_text(json.dumps(frozen, indent=2) + '\n')
    state_path = output / 'audit_state.json'
    state = dict(status='running', phase='starting', pid=os.getpid(), jobs=[],
                 checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), training_started=False,
                 worlds=8, new_layout_seeds=[20261022, 20261023], long_deadline_s=600,
                 started_at=datetime.now(timezone.utc).isoformat())

    def write():
        temporary = state_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    def unchanged():
        return all(sha(ROOT / name) == digest for name, digest in manifest.items()) and all(
            sha(name) == digest for name, digest in frozen.items())

    def run(name, command):
        if not unchanged():
            raise RuntimeError('frozen input or source changed')
        log_path = output / (name + '.log')
        with log_path.open('w') as log:
            child = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state.update(phase=name, child_pid=child.pid)
            state['jobs'].append(dict(name=name, pid=child.pid, command=[str(c) for c in command],
                                      log=str(log_path), started_at=datetime.now(timezone.utc).isoformat()))
            write()
            code = child.wait()
        state['jobs'][-1].update(exit_code=code, finished_at=datetime.now(timezone.utc).isoformat())
        write()
        if code or not unchanged():
            raise RuntimeError(f'{name} failed or frozen inputs changed')

    write()
    try:
        existing = [summarize_report(path) for path in old]
        (output / 'existing_u74_audit.json').write_text(json.dumps(existing, indent=2) + '\n')
        wrapper = ROOT / 'training/scripts/run_navrl_isaac_python.sh'
        destinations = []
        for seed, duration, name in ((20261022, 240, 'new_layout_20261022_240s'),
                                     (20261023, 240, 'new_layout_20261023_240s'),
                                     (20261020, 600, 'same_layout_20261020_600s')):
            destination = output / (name + '.json')
            run(name, [wrapper, ROOT / 'training/scripts/evaluate_velocity_exploration.py', '--config', config,
                       '--isaac-config', snapshot / 'configs/isaac_single.yaml', '--checkpoint', checkpoint,
                       '--num-worlds', 8, '--steps', duration * 10, '--episode-seconds', duration,
                       '--layout-seed', seed, '--seed', 0, '--output', destination])
            report = json.loads(destination.read_text())
            if not report.get('passed'):
                raise RuntimeError('native evaluation incomplete: ' + name)
            summary = summarize_report(destination)
            destination.with_suffix('.audit.json').write_text(json.dumps(summary, indent=2) + '\n')
            destinations.append(destination)
        comparison = compare_duration_reports(json.loads(old[0].read_text()), json.loads(destinations[-1].read_text()))
        (output / 'duration_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/racer_velocity_generalization_mpl')
        os.environ.setdefault('MPLBACKEND', 'Agg')
        for name, paths in (('new_layouts', destinations[:2]), ('duration', [old[0], destinations[-1]])):
            run(name + '_plots', ['/home/lww4090/anaconda3/bin/python',
                ROOT / 'training/scripts/plot_velocity_coverage.py', *paths,
                '--output-dir', output / 'figures' / name])
        state.update(status='completed', phase='completed', source_unchanged=unchanged(),
                     duration_common_prefix_passed=comparison['prefix_passed'],
                     interpretation='Frozen-policy evaluation only; extra-time causal comparison requires common-prefix check.')
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['finished_at'] = datetime.now(timezone.utc).isoformat()
        write()
    return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
