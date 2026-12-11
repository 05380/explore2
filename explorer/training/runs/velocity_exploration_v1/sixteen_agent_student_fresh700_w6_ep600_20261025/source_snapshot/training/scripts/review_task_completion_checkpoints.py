#!/usr/bin/env python3
"""Fixed-policy, same-scene native evaluations; never updates a learner.

Freeze the audited training source and run rule / parent / final selectors with
the same sensor, task, execution, and observation setup. One seed is diagnostic,
not a generalization experiment. All native and audit exit codes are retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, out = args.training_run.resolve(), args.output.resolve()
    protocol = json.loads((run / 'protocol.json').read_text())
    status = json.loads((run / 'status.json').read_text())
    if status['stage'] != 'training_budget_complete_evaluation_pending':
        raise ValueError('requires completed training')
    checkpoints = [Path(protocol.get('history_parent_checkpoint',protocol['initialization'])), Path(status['latest_checkpoint'])]
    if not all(p.is_file() for p in checkpoints):
        raise ValueError('checkpoint missing')
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / 'frozen/training'
    source = run / 'frozen/training'
    for rel in ('training/racer_rmappo', 'training/scripts', 'configs'):
        shutil.copytree(source / rel, frozen / rel,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (frozen / 'third_party').symlink_to((source / 'third_party').resolve(), target_is_directory=True)
    steps=[protocol['initial_train_steps'],status['saved_total_steps']]
    cases = [('rule', None), (f'ppo_{steps[0]}', checkpoints[0]), (f'ppo_{steps[1]}', checkpoints[1])]
    hashes = {str(p.relative_to(frozen)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in frozen.rglob('*') if p.is_file() and p.suffix in ('.py', '.yaml')}
    save(out / 'frozen_sources.json', hashes)
    save(out / 'protocol.json', dict(scope=__doc__, training_run=str(run),
        training_updates=0, checkpoint_steps=steps,
        checkpoint_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints},
        cases=[n for n, _ in cases], action_mode='greedy', decision_budget=120,
        source_root=str(frozen), seed=7,
        caveat='Single fixed scene/initial condition; descriptive comparison only.'))
    state = dict(stage='starting', driver_pid=os.getpid(), active_native_jobs=False,
                 training_updates=0, results=[])
    save(out / 'status.json', state)
    try:
        for name, checkpoint in cases:
            directory = out / name
            command = [sys.executable, '-u', str(frozen / 'training/scripts/diagnose_isaac_native_planner.py'),
                '--headless', '--case', 'candidate_compare', '--comparison-policy', 'ppo' if checkpoint else 'rule',
                '--config', str(frozen / 'configs/exploration_v5_task_completion_isaac.yaml'),
                '--task-config', str(frozen / 'configs/exploration_v5_task_completion.yaml'),
                '--vehicle-config', str(frozen / 'configs/exploration_v3_vehicle.yaml'),
                '--record-depth', '--output', str(directory)]
            if checkpoint:
                command += ['--checkpoint', str(checkpoint)]
            save(out / (name + '_command.json'), command)
            with (out / (name + '.log')).open('w') as log:
                child = subprocess.Popen(command, cwd=frozen, stdout=log, stderr=subprocess.STDOUT)
                state.update(stage='native_evaluation', case=name, native_pid=child.pid, active_native_jobs=True)
                save(out / 'status.json', state)
                code = child.wait()
            execution = dict(exit_code=code, native_shutdown_returned='ISAAC_NATIVE_SHUTDOWN_RETURNED' in
                             (out / (name + '.log')).read_text(errors='replace'))
            state.update(stage='auditing', active_native_jobs=False)
            save(out / 'status.json', state)
            save(out / (name + '_execution.json'), execution)
            result = dict(case=name, **execution)
            if (directory / 'report.json').is_file():
                audit = [sys.executable, str(frozen / 'training/scripts/audit_candidate_evaluation.py'),
                         str(directory), '--source-root', str(frozen)]
                if checkpoint:
                    audit += ['--checkpoint', str(checkpoint)]
                with (out / (name + '_audit.log')).open('w') as log:
                    result['audit_exit_code'] = subprocess.run(audit, cwd=frozen, stdout=log,
                        stderr=subprocess.STDOUT).returncode
                report = json.loads((directory / 'report.json').read_text())
                result['runtime_passed'] = report['passed']
                result['summary'] = report.get('comparison_summary')
                result['final_completion'] = report.get('task_completion_checks', [None])[-1]
                result['initial_observation_sha256'] = report.get('comparison_summary', {}).get('initial_observation_sha256')
            state['results'].append(result)
            save(out / 'status.json', state)
        digests = [r.get('initial_observation_sha256') for r in state['results']]
        state.update(stage='evaluation_complete', active_native_jobs=False,
            initial_observation_matched=bool(digests[0] and len(set(digests)) == 1),
            all_native_and_audits_passed=all(r['exit_code'] == 0 and r['native_shutdown_returned'] and
                r.get('audit_exit_code') == 0 for r in state['results']))
        save(out / 'status.json', state)
    except BaseException:
        state.update(stage='review_required', error=traceback.format_exc())
        save(out / 'status.json', state)
        raise


if __name__ == '__main__':
    main()
