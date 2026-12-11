#!/usr/bin/env python3
"""Freeze an outdoor Isaac diagnostic suite and queue it after a running course.

No policy updates or concurrent Isaac jobs. Failed competence is recorded;
failed physical safety or data integrity stops the suite.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
if (Path(__file__).resolve().parent / 'frozen/training').is_dir():
    ROOT = Path(__file__).resolve().parent / 'frozen/training'
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.outdoor_curriculum import build_cases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(pid=pid, start_ticks=int(fields[19]),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except FileNotFoundError:
        return None


def dependency_ready(status, expected_identity, actual_identity):
    """Failure or disappearance never permits silently skipping the parent."""
    if status['status'] == 'failed':
        raise RuntimeError('Indoor course failed; inspect its evidence before outdoor execution')
    if status['status'] != 'complete':
        if actual_identity != expected_identity:
            raise RuntimeError('Indoor driver disappeared or PID was reused before completion')
        return False
    return actual_identity != expected_identity


def prepare(output, parent):
    status = json.loads((parent / 'driver_status.json').read_text())
    identity = process_identity(status['pid'])
    if status['status'] != 'training' or identity is None:
        raise ValueError('Expected the declared live indoor training dependency')
    if shutil.disk_usage(output.parent).free / 2**30 < 30:
        raise RuntimeError('Need 30 GiB free to prepare the bounded suite with reserve')
    base = parent / 'frozen/training'
    original_manifest = json.loads((parent / 'source_manifest.json').read_text())
    if not all(digest(base / p) == h for p, h in original_manifest.items()):
        raise ValueError('Parent frozen sources changed')
    task = yaml.safe_load((base / 'configs/outward_potential_categorical.yaml').read_text())
    config = yaml.safe_load((base / 'configs/isaac_single.yaml').read_text())
    cases = build_cases(task, config)
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / 'frozen/training'
    # Copy the parent's actual runtime to retain its indoor pilots as controls.
    shutil.copytree(base, frozen, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    scripts = frozen / 'training/scripts'
    for name in ('run_outdoor_bridge.py', 'summarize_outward_evaluation.py'):
        shutil.copy2(ROOT / 'training/scripts' / name, scripts / name)
    shutil.copy2(ROOT / 'training/racer_rmappo/outdoor_curriculum.py', frozen / 'training/racer_rmappo/outdoor_curriculum.py')
    shutil.copy2(parent / 'initial_weights.pt', output / 'initial_weights.pt')
    shutil.copy2(Path(__file__), output / 'driver.py')
    evaluation_cases = []
    for case in cases:
        name = case['name']
        config_path = frozen / f'configs/bridge_{name}_isaac.yaml'
        config_path.write_text(yaml.safe_dump(case['config'], sort_keys=False))
        for policy in ('ppo', 'rule'):
            variant = copy.deepcopy(case['task'])
            variant['comparison']['network_action_mode'] = 'categorical' if policy == 'ppo' else 'greedy'
            variant['comparison']['action_sampling_seed'] = 29
            task_path = frozen / f'configs/bridge_{name}_{policy}.yaml'
            task_path.write_text(yaml.safe_dump(variant, sort_keys=False))
            evaluation_cases.append(dict(name=f'{name}_{policy}', scene=name, policy=policy,
                config=str(config_path.relative_to(frozen)), task_config=str(task_path.relative_to(frozen)),
                kind=case['kind'], layout=case['layout'], static_checks=case['static_checks']))
    controls = []
    for policy in ('ppo', 'rule'):
        directory = parent / f'pilot_{policy}'
        gate = json.loads((directory / 'evaluation_gate.json').read_text())
        if not gate['passed'] or gate['report_sha256'] != digest(directory / 'report.json'):
            raise ValueError('Audited indoor control required')
        controls.append(dict(name=f'indoor_{policy}', directory=str(directory),
            report_sha256=digest(directory / 'report.json'), gate_sha256=digest(directory / 'evaluation_gate.json')))
    manifest = {str(p.relative_to(frozen)): digest(p)
        for folder in ('training/racer_rmappo', 'training/scripts', 'configs')
        for p in sorted((frozen / folder).rglob('*')) if p.is_file()}
    write(output / 'source_manifest.json', manifest)
    protocol = dict(schema='outdoor_bridge_diagnostic_v1', created_unix_s=time.time(),
        dependency_directory=str(parent), dependency_process=identity,
        dependency_protocol_sha256=digest(parent / 'protocol.json'),
        dependency_manifest_sha256=digest(parent / 'source_manifest.json'),
        driver_sha256=digest(output / 'driver.py'), source_manifest_sha256=digest(output / 'source_manifest.json'),
        checkpoint_sha256=digest(output / 'initial_weights.pt'),
        initial_checkpoint_steps=json.loads((parent / 'protocol.json').read_text())['source_checkpoint_steps'],
        cases=evaluation_cases, controls=controls, evaluation_seconds_per_case=360,
        episode_count=8, policy_updates=0, maximum_simultaneous_native_worlds=1,
        minimum_free_gpu_mib=7168, minimum_available_ram_gib=12, minimum_free_disk_gib=30,
        dependency_and_resource_wait_timeout_s=72*3600, stage_timeout_s=3600,
        camera_range_m=[.2, 5.], obstacle_outer_gap_m=1., peer_outer_gap_m=1.,
        primary_outcomes=['real depth validity and source surfaces', 'new observed safe connected cells',
            'availability of safe outside candidates', 'actual east exit and new-cell observations',
            'last 120 steps measured new voxels', 'physical safety'],
        limitations=['diagnostic, not additional training or automatic course promotion',
            'simple trunk/crown/solid building proxies, not the final forest assets',
            'one checkpoint and action seed; two outdoor layout seeds, no statistical claim',
            'surveyed launch prior retained; unknown sky is never marked free',
            '20 m ground with existing 30 m map grid; fixed east task is not full-area exploration'])
    write(output / 'protocol.json', protocol)
    print(json.dumps(dict(output=str(output), cases=len(evaluation_cases),
        static_checks_passed=all(c['static_checks']['passed'] for c in evaluation_cases),
        native_execution_started=False), indent=2))


def resources(root):
    memory = {r.split(':')[0]: int(r.split()[1]) for r in Path('/proc/meminfo').read_text().splitlines()}
    gpu = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    return dict(free_disk_gib=shutil.disk_usage(root).free/2**30,
        available_ram_gib=memory['MemAvailable']/2**20, free_gpu_mib=float(gpu.strip()))


def execute(root):
    protocol = json.loads((root / 'protocol.json').read_text())
    frozen = root / 'frozen/training'
    scripts = frozen / 'training/scripts'
    parent = Path(protocol['dependency_directory'])
    if digest(root / 'driver.py') != protocol['driver_sha256'] or digest(root / 'source_manifest.json') != protocol['source_manifest_sha256']:
        raise ValueError('Changed driver/source manifest')
    if digest(root / 'initial_weights.pt') != protocol['checkpoint_sha256']:
        raise ValueError('Changed checkpoint')
    if not all(digest(frozen / p) == h for p, h in json.loads((root / 'source_manifest.json').read_text()).items()):
        raise ValueError('Changed frozen sources')
    fd = os.open(root / '.queue.lock', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd)
    state = dict(status='queued_waiting_for_indoor_course', pid=os.getpid(),
        started_unix_s=time.time(), dependency=str(parent), native_cases_completed=0, stages=[])
    def save():
        state['heartbeat_unix_s'] = time.time()
        write(root / 'status.json', state)
    active = None
    def terminate():
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM)
                active.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait(timeout=15)
            except ProcessLookupError:
                pass
    def on_signal(signum, frame):
        raise InterruptedError(f'Queue received signal {signum}')
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    def command(name, args):
        nonlocal active
        resource = resources(root)
        if resource['free_disk_gib'] < 20 or resource['available_ram_gib'] < 12:
            raise RuntimeError('Resource reserve reached')
        row = dict(name=name, status='running', command=[str(a) for a in args], started_unix_s=time.time())
        state['stages'].append(row)
        with (root / (name + '.log')).open('w') as log:
            active = subprocess.Popen(row['command'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            row['pid'] = active.pid
            save()
            while active.poll() is None:
                if time.time() - row['started_unix_s'] > protocol['stage_timeout_s']:
                    raise TimeoutError(name)
                resource = resources(root)
                if resource['free_disk_gib'] < 20 or resource['available_ram_gib'] < 12:
                    raise RuntimeError('Resource reserve reached')
                state['resources'] = resource
                save()
                time.sleep(10)
            row.update(exit_code=active.returncode, status='complete' if active.returncode == 0 else 'failed',
                       wall_s=time.time()-row['started_unix_s'])
            save()
            if active.returncode:
                raise RuntimeError(f'{name} exited {active.returncode}')
            active = None
    save()
    try:
        deadline = time.time() + protocol['dependency_and_resource_wait_timeout_s']
        def wait_ready():
            while True:
                if time.time() > deadline:
                    raise TimeoutError('Dependency/resource wait exceeded declared budget')
                parent_status = json.loads((parent / 'driver_status.json').read_text())
                ready = dependency_ready(parent_status, protocol['dependency_process'],
                    process_identity(protocol['dependency_process']['pid']))
                resource = resources(root)
                enough = resource['free_disk_gib'] >= protocol['minimum_free_disk_gib'] and resource['available_ram_gib'] >= protocol['minimum_available_ram_gib'] and resource['free_gpu_mib'] >= protocol['minimum_free_gpu_mib']
                state.update(resources=resource, dependency_status=parent_status['status'],
                    status='queued_waiting_for_indoor_course' if not ready else 'queued_waiting_for_resources')
                save()
                if ready and enough:
                    return
                time.sleep(30)
        wait_ready()
        if digest(parent / 'protocol.json') != protocol['dependency_protocol_sha256'] or digest(parent / 'source_manifest.json') != protocol['dependency_manifest_sha256']:
            raise ValueError('Dependency protocol changed')
        for control in protocol['controls']:
            directory = Path(control['directory'])
            if digest(directory / 'report.json') != control['report_sha256'] or digest(directory / 'evaluation_gate.json') != control['gate_sha256']:
                raise ValueError('Indoor control changed')
        evaluations = []
        for case in protocol['cases']:
            wait_ready()
            state.update(status='evaluating', current_case=case['name'])
            save()
            directory = root / case['name']
            checkpoint = root / 'initial_weights.pt'
            args = [sys.executable, '-u', scripts / 'diagnose_isaac_native_planner.py', '--headless',
                '--case', 'candidate_compare', '--comparison-policy', case['policy'],
                '--config', frozen / case['config'], '--task-config', frozen / case['task_config'],
                '--record-depth', '--output', directory]
            if case['policy'] == 'ppo':
                args += ['--checkpoint', checkpoint]
            command(case['name'], args)
            audit = [sys.executable, scripts / 'audit_candidate_evaluation.py', directory, '--source-root', frozen]
            if case['policy'] == 'ppo':
                audit += ['--checkpoint', checkpoint]
            command(case['name'] + '_audit', audit)
            command(case['name'] + '_depth_geometry', [sys.executable, scripts / 'audit_depth_scene_geometry.py', directory])
            command(case['name'] + '_outward', [sys.executable, scripts / 'summarize_outward_evaluation.py', directory, '--output', directory / 'outward_summary.json'])
            evaluations.append(dict(case=case, gate=json.loads((directory / 'evaluation_gate.json').read_text()),
                depth=json.loads((directory / 'depth_scene_geometry_audit.json').read_text()),
                outward=json.loads((directory / 'outward_summary.json').read_text())))
            state['native_cases_completed'] += 1
            write(root / 'comparison.json', dict(evaluations=evaluations, suite_complete=False, native_outdoor_training_proven=False))
            save()
        write(root / 'comparison.json', dict(evaluations=evaluations, controls=protocol['controls'], suite_complete=True,
            protocol_sha256=digest(root / 'protocol.json'), native_outdoor_training_proven=False, swarm_proven=False))
        state.update(status='complete', completed_unix_s=time.time())
        save()
    except BaseException as exc:
        terminate()
        state.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--after-course', type=Path)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.prepare and args.output and args.after_course and not args.run:
        prepare(args.output.resolve(), args.after_course.resolve())
    elif args.run and not args.prepare and not args.output and not args.after_course:
        execute(args.run.resolve())
    else:
        parser.error('Use --prepare --output NEW_ROOT --after-course RUN or --run ROOT')
