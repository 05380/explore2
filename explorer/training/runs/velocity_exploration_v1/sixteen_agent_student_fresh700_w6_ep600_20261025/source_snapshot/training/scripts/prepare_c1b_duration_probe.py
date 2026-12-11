#!/usr/bin/env python3
"""Freeze a bounded 96-to-360 s evaluation, retaining the original failure."""
import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duration_task(base, *, mode):
    task = copy.deepcopy(base)
    task['candidate_ppo']['episode_steps'] = 360
    task['candidate_ppo']['eval_steps'] = 360
    task['comparison'].update(steps=360, network_action_mode=mode, action_sampling_seed=29)
    return task


def prepare(output):
    parent = ROOT / 'runs/exploration_v3/c1b_panorama_20261009'
    previous = json.loads((parent / 'verification.json').read_text())
    assert previous['passed'] and previous['outward_gate_passed'] is False
    assert all(sha(Path(e['path'])) == e['sha256'] for e in previous['artifacts'])
    old = json.loads((parent / 'protocol.json').read_text())
    reference = json.loads((parent / 'panorama__after_greedy/report.json').read_text())
    changes = [p for p, h in reference['source_sha256'].items() if p.endswith('.py') and sha(ROOT / p) != h]
    if changes:
        raise ValueError('Execution code changed: ' + str(changes))
    base = yaml.safe_load((parent / 'frozen/training/configs/c1b_panorama_greedy.yaml').read_text())
    assert base['candidate_ppo']['episode_steps'] == base['comparison']['steps'] == 96
    suite = copy.deepcopy(old['suite'])
    suite.update(schema='c1b_duration_feasibility_v1', steps=360, maximum_new_decisions=1080,
        maximum_new_native_runs=3, training_steps=0,
        scope='Same panorama proposal and 10x8 m scene, fixed 360 s budget; independent of the failed 96 s gate.',
        hypothesis='The continuing information gain at 96 s may enable a safe outward route under a longer budget.',
        comparison_reference=str(parent),
        comparison_scope='Frozen 3840-step model, rule and PPO greedy/categorical seed 29. No parameter update.',
        time_feature_caveat='episode_remaining = 1 - high_steps / episode_steps changes for PPO. Do not attribute all PPO differences solely to additional execution after 96 s.',
        rule_prefix_diagnostic='Compare 96 s actual actions, sensor maps and pose traces. Prefix mismatch invalidates a clean extra-time causal claim, not measured long-run feasibility.',
        decision_rule='All independent integrity audits must pass. At least one selector must meet every unchanged outward gate to establish 360 s single-scene feasibility. No automatic mastery or training claim.',
        stop_rule='At most three 360 s native runs. Stop on native or independent integrity failure. Retain capability failures and never extend this budget within the experiment.')
    suite['reference_reports_sha256'] = {str(parent / item['name'] / 'report.json'): sha(parent / item['name'] / 'report.json') for item in old['planned']}
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / 'frozen/training'
    shutil.copytree(parent / 'frozen/training', frozen, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    planned = []
    for variant in ['rule', 'after_greedy', 'after_sampled']:
        mode = 'categorical' if variant == 'after_sampled' else 'greedy'
        task = duration_task(base, mode=mode)
        config = 'c1b_duration_' + mode + '.yaml'
        (frozen / 'configs' / config).write_text(yaml.safe_dump(task, sort_keys=False))
        planned.append(dict(case='panorama_360s', variant=variant, name='duration__' + variant,
            checkpoint=None if variant == 'rule' else 'after', config=config))
    shutil.copy2(parent / 'after_policy.pt', output / 'after_policy.pt')
    analysis = output / 'analysis_tools'
    analysis.mkdir()
    shutil.copy2(Path(__file__), analysis / Path(__file__).name)
    shutil.copy2(ROOT / 'training/scripts/summarize_c1b_straight_pilot.py', analysis / 'summarize_c1b_straight_pilot.py')
    (output / 'suite.yaml').write_text(yaml.safe_dump(suite, sort_keys=False))
    manifest = {str(p.relative_to(frozen)): sha(p) for folder in ['training/racer_rmappo', 'training/scripts', 'configs'] for p in sorted((frozen / folder).rglob('*')) if p.is_file()}
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    protocol = dict(schema='c1b_duration_probe_v1', created_unix_s=time.time(), parent=str(parent),
        parent_verification_sha256=sha(parent / 'verification.json'), suite=suite,
        suite_sha256=sha(output / 'suite.yaml'), source_manifest_sha256=sha(output / 'source_manifest.json'),
        baseline_task=base, base_task=duration_task(base, mode='greedy'), planned=planned,
        checkpoints=dict(after=dict(source=str(parent / 'after_policy.pt'), file='after_policy.pt', sha256=sha(output / 'after_policy.pt'))),
        intentional_task_changes=['candidate_ppo.episode_steps', 'candidate_ppo.eval_steps', 'comparison.steps'],
        runtime_changes_from_parent=changes, training_steps=0)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), runs=3, steps_each=360, runtime_changes=changes,
        changed_fields=protocol['intentional_task_changes'], gate_unchanged=suite['gate'] == old['suite']['gate']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output.resolve())
