#!/usr/bin/env python3
"""Freeze and run longer native PPO training; evaluate only after all new steps.

Four independent single-drone worlds. Segment boundaries retain optimizer/RNG,
but start fresh physics episodes. Never stop the prerequisite or other jobs.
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

TRAINING = Path(__file__).resolve().parents[2]
PLOT_PYTHON = '/home/lww4090/anaconda3/envs/NavRL/bin/python'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def prepare(root, baseline):
    import torch
    bp = json.loads((baseline / 'protocol.json').read_text())
    old = baseline / 'frozen/training'
    task = yaml.safe_load((old / bp['cases'][0]['task_config']).read_text())
    config = yaml.safe_load((old / bp['cases'][0]['config']).read_text())
    original_budget = task['candidate_ppo']['total_steps']
    if original_budget != 30720 or config['camera']['max_depth_m'] != 10.0:
        raise ValueError('Expected the 30720-step plan and 10 m prerequisite')
    if any(k in task for k in ('task_potential', 'view_retry')) or task['candidate_ppo'].get('rule_guidance'):
        raise ValueError('This longer-training comparison must keep ordinary rewards, without teacher')
    checkpoint = baseline / 'policy.pt'
    if sha(checkpoint) != bp['checkpoint_sha256']:
        raise ValueError('Prerequisite checkpoint hash mismatch')
    metadata = torch.load(checkpoint, map_location='cpu', weights_only=True)
    root.mkdir(parents=True, exist_ok=False)
    frozen = root / 'frozen/training'
    shutil.copytree(old, frozen, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(Path(__file__), root / 'driver.py')
    shutil.copy2(checkpoint, root / 'initial_weights.pt')
    task['candidate_ppo']['total_steps'] = original_budget * 2
    task['diagnostic_scope'] = '10 m outdoor PPO, 61440 new steps; ordinary measured reward, no teacher.'
    for key, value in [('episode_steps', 360), ('eval_steps', 360), ('rollout_steps', 768)]:
        task['candidate_ppo'][key] = value
    task['comparison']['steps'] = 360
    task['mission']['max_sim_time_s'] = 360.0
    (frozen / 'configs/depth10_long_task.yaml').write_text(yaml.safe_dump(task, sort_keys=False))
    (frozen / 'configs/depth10_long_isaac.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    for variant, mode, seed in [('greedy', 'greedy', 29), ('categorical29', 'categorical', 29), ('categorical97', 'categorical', 97)]:
        evaluated = copy.deepcopy(task)
        evaluated['comparison'].update(network_action_mode=mode, action_sampling_seed=seed)
        (frozen / f'configs/depth10_final_{variant}.yaml').write_text(yaml.safe_dump(evaluated, sort_keys=False))
    manifest = {str(p.relative_to(frozen)): sha(p)
                for folder in ('training/racer_rmappo', 'training/scripts', 'configs')
                for p in sorted((frozen / folder).rglob('*')) if p.is_file()}
    write(root / 'source_manifest.json', manifest)
    protocol = dict(
        schema='depth10_doubled_actual_ppo_budget_v1', created_unix_s=time.time(),
        prerequisite=str(baseline), prerequisite_protocol_sha256=sha(baseline / 'protocol.json'),
        initial_checkpoint_sha256=sha(root / 'initial_weights.pt'),
        historical_source_train_steps=int(metadata['train_steps']),
        previous_planned_new_steps=original_budget, new_training_steps=original_budget * 2,
        segments=4, steps_per_segment=15360, workers=4, rollout_per_worker=192,
        samples_per_update=768, total_updates=80, full_episodes_expected=160,
        segment_tail_steps_per_worker=240, episode_steps=360,
        weights_only_transfer_at_sensor_change=True, old_steps_count_toward_new_budget=False,
        optimizer_rng_restored_between_segments=True, fresh_physics_per_segment=True,
        performance_evaluation_at_new_steps=[61440],
        final_evaluations=['greedy', 'categorical29', 'categorical97'],
        camera_range_m=[0.2, 10.0], teacher_guidance=False, reward_changed=False,
        independent_single_drone_worlds=True, swarm_training=False,
        minimum_initial_free_disk_gib=145, minimum_free_disk_gib=20,
        minimum_available_ram_gib=12, minimum_initial_free_gpu_mib=20000,
        prerequisite_timeout_s=7200, training_stage_timeout_s=43200,
        audit_stage_timeout_s=21600, evaluation_stage_timeout_s=3600,
        source_manifest_sha256=sha(root / 'source_manifest.json'), driver_sha256=sha(root / 'driver.py'),
        primary_outcomes=['new observed voxels in assigned region', 'new safe connected cells',
                          'legal outside candidates', 'sustained actual excursion', 'safe execution'],
        limitations=['one four-tree outdoor training layout, no proof of whole-area or swarm exploration',
                     'fixed 360 s episodes; segment tails excluded from full-episode averages',
                     'missing depth remains unknown; longer learning cannot guarantee a safe exit route',
                     '3 final policy evaluations are an engineering comparison, not statistical evidence'],
        stop_conditions=['native safety failure', 'nonfinite PPO update', 'integrity failure',
                         'resource reserve', 'stage timeout'],
        stop_for_low_reward_or_no_outward_progress=False)
    write(root / 'protocol.json', protocol)
    print(json.dumps(check(root), indent=2))


def stages(root, p):
    frozen = root / 'frozen/training'
    scripts = frozen / 'training/scripts'
    common = ['--config', frozen / 'configs/depth10_long_isaac.yaml',
              '--vehicle-config', frozen / 'configs/exploration_v3_vehicle.yaml']
    runs = []
    previous = root / 'initial_weights.pt'
    for index in range(p['segments']):
        target = (index + 1) * p['steps_per_segment']
        name = f'train_to_{target:05d}'
        directory = root / name
        command = [sys.executable, '-u', scripts / 'train_candidate_parallel.py', *common,
                   '--task-config', frozen / 'configs/depth10_long_task.yaml', '--workers', str(p['workers']),
                   '--rollout-per-worker', str(p['rollout_per_worker']), '--steps', str(p['steps_per_segment']),
                   '--record-depth', '--output', directory, '--resume' if index else '--init-weights', previous]
        yield name, command, p['training_stage_timeout_s'], 'training', directory, target
        yield name + '_audit', [sys.executable, scripts / 'audit_parallel_candidate_run.py', directory, '--sensor-audits'], p['audit_stage_timeout_s'], 'integrity', None, target
        if index:
            yield name + '_resume_audit', [sys.executable, scripts / 'audit_resume_boundary.py', directory], 3600, 'integrity', None, target
        runs.append(directory)
        yield name + '_summary', [sys.executable, scripts / 'summarize_completed_training.py', *runs, '--output', root / f'summary_{target:05d}'], 3600, 'summary', None, target
        yield name + '_curves', [PLOT_PYTHON, scripts / 'plot_parallel_training_progress.py', *runs, '--output', root / f'curves_{target:05d}'], 3600, 'summary', None, target
        previous = directory / 'candidate_policy.pt'
    for variant in p['final_evaluations']:
        name = 'final_' + variant
        directory = root / name
        yield name, [sys.executable, '-u', scripts / 'diagnose_isaac_native_planner.py', *common,
                     '--headless', '--case', 'candidate_compare', '--comparison-policy', 'ppo',
                     '--task-config', frozen / f'configs/depth10_final_{variant}.yaml', '--checkpoint', previous,
                     '--record-depth', '--output', directory], p['evaluation_stage_timeout_s'], 'evaluation', None, p['new_training_steps']
        yield name + '_audit', [sys.executable, scripts / 'audit_candidate_evaluation.py', directory,
                               '--source-root', frozen, '--checkpoint', previous], p['audit_stage_timeout_s'], 'integrity', None, p['new_training_steps']
        yield name + '_outward', [sys.executable, scripts / 'summarize_outward_evaluation.py', directory,
                                 '--output', directory / 'outward_summary.json'], 3600, 'summary', None, p['new_training_steps']


def check(root):
    p = json.loads((root / 'protocol.json').read_text())
    checks = dict(driver=sha(root / 'driver.py') == p['driver_sha256'],
                  source_manifest=sha(root / 'source_manifest.json') == p['source_manifest_sha256'],
                  checkpoint=sha(root / 'initial_weights.pt') == p['initial_checkpoint_sha256'],
                  source_files=all(sha(root / 'frozen/training' / rel) == h for rel, h in json.loads((root / 'source_manifest.json').read_text()).items()),
                  doubled=p['new_training_steps'] == 2 * p['previous_planned_new_steps'],
                  budget=p['segments'] * p['steps_per_segment'] == p['new_training_steps'],
                  updates=p['total_updates'] * p['workers'] * p['rollout_per_worker'] == p['new_training_steps'])
    schedule = list(stages(root, p))
    planned = 0
    for _, command, _, kind, _, _ in schedule:
        if kind == 'training':
            planned += int(command[command.index('--steps') + 1])
        if kind == 'evaluation' and planned != p['new_training_steps']:
            raise ValueError('Performance evaluation before the complete training budget')
    checks['evaluation_after_full_budget'] = planned == p['new_training_steps']
    if not all(checks.values()):
        raise ValueError(checks)
    return dict(passed=True, checks=checks, stage_count=len(schedule), new_steps=planned)


def resources(root, p):
    memory = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    result = dict(free_disk_gib=shutil.disk_usage(root).free / 2**30, available_ram_gib=memory['MemAvailable'] / 2**20)
    if result['free_disk_gib'] < p['minimum_free_disk_gib'] or result['available_ram_gib'] < p['minimum_available_ram_gib']:
        raise RuntimeError(f'Resource reserve reached: {result}')
    return result


def stop_owned(process):
    if process.poll() is not None:
        return
    # Let the learner save its report and close its own native workers first.
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)


def run(root):
    check(root)
    p = json.loads((root / 'protocol.json').read_text())
    baseline = Path(p['prerequisite'])
    if (root / 'status.json').exists():
        raise RuntimeError('Existing run status: do not silently restart or overwrite')
    state = dict(status='waiting_for_baseline', pid=os.getpid(), started_unix_s=time.time(), stages=[],
                 completed_new_steps=0, audited_new_steps=0, requested_new_steps=p['new_training_steps'])
    def save():
        state['heartbeat_unix_s'] = time.time()
        write(root / 'status.json', state)
    active = None
    save()
    try:
        start = time.monotonic()
        while True:
            state['resources'] = resources(root, p)
            b = json.loads((baseline / 'status.json').read_text())
            state['prerequisite_status'] = b['status']
            if b['status'] == 'complete':
                result = json.loads((baseline / 'comparison.json').read_text())
                if not result['passed'] or sha(baseline / 'protocol.json') != p['prerequisite_protocol_sha256']:
                    raise RuntimeError('Prerequisite integrity failure')
                state['baseline_comparison_sha256'] = sha(baseline / 'comparison.json')
                break
            if b['status'] == 'failed':
                raise RuntimeError('Prerequisite failed; inspect evidence before starting training')
            if time.monotonic() - start > p['prerequisite_timeout_s']:
                raise TimeoutError('Prerequisite did not complete; no process was stopped')
            save()
            time.sleep(10)
        if resources(root, p)['free_disk_gib'] < p['minimum_initial_free_disk_gib']:
            raise RuntimeError('Insufficient initial disk budget for all four recorded segments')
        free_gpu = float(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10).strip())
        if free_gpu < p['minimum_initial_free_gpu_mib']:
            raise RuntimeError('GPU occupied after baseline; leave other processes untouched')
        for name, command, timeout, kind, directory, target in stages(root, p):
            state['resources'] = resources(root, p)
            if kind == 'evaluation' and state['audited_new_steps'] != p['new_training_steps']:
                raise RuntimeError('Final evaluation requires all training steps to pass audit')
            with (root / (name + '.log')).open('w') as log:
                active = subprocess.Popen([str(x) for x in command], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                row = dict(name=name, kind=kind, status='running', pid=active.pid,
                           command=[str(x) for x in command], started_unix_s=time.time())
                state['status'] = kind
                state['stages'].append(row)
                save()
                print('START', name, active.pid, flush=True)
                start = time.monotonic()
                while active.poll() is None:
                    state['resources'] = resources(root, p)
                    if time.monotonic() - start > timeout:
                        raise TimeoutError(name)
                    if directory is not None and (directory / 'run_status.json').exists():
                        live = json.loads((directory / 'run_status.json').read_text())
                        state['completed_new_steps'] = live.get('cumulative_train_steps', live.get('initial_train_steps', 0))
                        state['current_training_status'] = live['status']
                        state['current_performance'] = live.get('performance', {})
                    save()
                    time.sleep(10)
                code = active.returncode
                active = None
                if code:
                    row.update(status='failed', exit_code=code)
                    raise RuntimeError(f'{name} exited {code}')
                if kind == 'training':
                    summary = json.loads((directory / 'summary.json').read_text())
                    if not summary['passed'] or summary['cumulative_train_steps'] != target:
                        raise RuntimeError('Training budget or native completion mismatch')
                    state['completed_new_steps'] = target
                if name.startswith('train_to_') and name.endswith('_audit') and not name.endswith('_resume_audit'):
                    audit = json.loads((root / name[:-6] / 'parallel_audit.json').read_text())
                    if not audit['passed'] or audit['partial'] or not audit['sensor_audits_included']:
                        raise RuntimeError('Incomplete training audit')
                    state['audited_new_steps'] = target
                row.update(status='complete', exit_code=0, wall_s=time.monotonic() - start)
                save()
        evaluations = {variant: json.loads((root / ('final_' + variant) / 'evaluation_gate.json').read_text()) for variant in p['final_evaluations']}
        write(root / 'comparison.json', dict(passed=all(v['passed'] for v in evaluations.values()),
              new_training_steps=state['audited_new_steps'], evaluations=evaluations,
              baseline_comparison=str(baseline / 'comparison.json'),
              protocol_sha256=sha(root / 'protocol.json'), learning_improvement_proven=False,
              scope='Full-budget evaluations; inspect physical exploration measures, not return alone.'))
        state.update(status='complete', completed_unix_s=time.time())
        save()
    except BaseException as error:
        if active is not None:
            stop_owned(active)
        if state['stages'] and state['stages'][-1]['status'] == 'running':
            state['stages'][-1].update(status='failed', error=repr(error))
        state.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'check', 'run'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    if args.mode == 'prepare':
        if args.baseline is None:
            parser.error('prepare requires --baseline')
        prepare(args.output.resolve(), args.baseline.resolve())
    elif args.mode == 'check':
        print(json.dumps(check(args.output.resolve()), indent=2))
    else:
        run(args.output.resolve())
