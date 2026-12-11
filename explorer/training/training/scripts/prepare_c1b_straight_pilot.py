#!/usr/bin/env python3
"""Freeze a geometry-only C1b transfer pilot before any native evaluation."""
import argparse, copy, hashlib, json, shutil, time
from pathlib import Path
import yaml
from candidate_validation_suite import make_task
ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output, east_wall_x=8.):
    if east_wall_x not in (6.,8.):
        raise ValueError("only the declared 10 m and 12 m pilots are supported")
    parent = ROOT / 'runs/exploration_v3/c1_validation_20261008_five_cases'
    verification = json.loads((parent / 'verification.json').read_text())
    if not verification['passed']:
        raise ValueError('previous evidence must pass integrity verification')
    old = json.loads((parent / 'source_manifest.json').read_text())
    changes = [p for p, digest in old.items() if p.endswith('.py') and sha(ROOT / p) != digest]
    if changes:
        raise ValueError('runtime changed: ' + str(changes))
    base = yaml.safe_load((ROOT / 'configs/exploration_v3_c1_local_move.yaml').read_text())
    case = dict(id=f'straight_{int(east_wall_x+4)}x8', room_center_xy_m=[(east_wall_x-4)/2, 0.], room_half_size_xy_m=[(east_wall_x+4)/2, 4.], spawn_position_m=[0., 0., 2.5])
    spec = dict(schema='c1b_straight_feasibility_pilot_v1', steps=96, sampling_seed=29,
        max_parallel_native=2, minimum_free_gib=20, cases=[case], training_steps=0,
        scope=f'Geometry-only transfer: extend the C1a east wall from x=4 to x={east_wall_x:g}. No interior wall; same candidate interface, reward, prior, timing and sensor.',
        gate=dict(minimum_new_voxels=200, minimum_new_safe_cells=4, minimum_new_cells_observed=2,
            minimum_east_of_launch_s=3., minimum_observed_completion_x_m=3., minimum_far_observed_goals=1,
            minimum_outer_gap_m=1., maximum_planner_failures=0, maximum_safety_overrides=0, maximum_terminations=0),
        decision_rule='Integrity must pass for all runs. At least one selector must meet every geometry/observation/safety criterion to establish this single-scene feasibility. Report PPO and rule separately. This does not promote C1a/C1b or establish learning.',
        stop_rule='Native or independent audit failure stops remaining work; capability failure is retained without changing scene, budget or threshold.',
        comparison_scope='Frozen 3840-step PPO greedy and categorical seed 29 plus rule. No new learning or baseline learning-effect claim.')
    if east_wall_x == 6.:
        reference = ROOT / 'runs/exploration_v3/c1b_straight_20261008_pilot'
        status = json.loads((reference/'driver_status.json').read_text())
        assert status['status']=='complete' and status['completed_cases']==3
        spec['comparison_reference'] = str(reference)
        spec['hypothesis'] = 'Shorter depth to the east wall may let initially reachable views certify the next safe cells. This is a geometry/range comparison, not a reward change or a learning-effect test.'
        spec['reference_reports_sha256'] = {str(p):sha(p) for p in sorted(reference.glob('*/report.json'))}
        assert len(spec['reference_reports_sha256'])==3
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / 'frozen/training'
    (frozen / 'training').mkdir(parents=True)
    for name in ['racer_rmappo', 'scripts']:
        shutil.copytree(ROOT / 'training' / name, frozen / 'training' / name, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'configs', frozen / 'configs')
    (frozen / 'third_party').symlink_to((ROOT / 'third_party').resolve(), target_is_directory=True)
    for mode in ['greedy', 'categorical']:
        task = make_task(base, case, mode=mode, seed=spec['sampling_seed'])
        task['diagnostic_scope'] = spec['scope']
        task['comparison']['scope'] = spec['comparison_scope']
        assert all(task[k] == base[k] for k in base if k not in ('scene_override', 'comparison', 'diagnostic_scope'))
        (frozen / 'configs' / f'c1b_straight_{mode}.yaml').write_text(yaml.safe_dump(task, sort_keys=False))
    checkpoint = parent / 'after_policy.pt'
    shutil.copy2(checkpoint, output / 'after_policy.pt')
    planned = [dict(case=case['id'], variant=v, name='straight__'+v, checkpoint=None if v=='rule' else 'after',
        config='c1b_straight_'+('categorical' if v=='after_sampled' else 'greedy')+'.yaml')
        for v in ['rule', 'after_greedy', 'after_sampled']]
    (output / 'suite.yaml').write_text(yaml.safe_dump(spec, sort_keys=False))
    manifest = {str(p.relative_to(frozen)): sha(p) for folder in ['training/racer_rmappo', 'training/scripts', 'configs']
        for p in sorted((frozen / folder).rglob('*')) if p.is_file()}
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    protocol = dict(schema=spec['schema'], created_unix_s=time.time(), parent=str(parent), parent_verification_sha256=sha(parent/'verification.json'),
        suite=spec, suite_sha256=sha(output/'suite.yaml'), base_task=base, source_manifest_sha256=sha(output/'source_manifest.json'),
        checkpoints=dict(after=dict(source=str(checkpoint), file='after_policy.pt', sha256=sha(checkpoint))),
        planned=planned, runtime_changes_from_parent=changes, training_steps=0)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps(dict(output=str(output), native_runs=3, steps_each=96, runtime_changes=changes), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--east-wall-x', type=float, choices=[6.,8.], default=8.)
    a=p.parse_args();prepare(a.output.resolve(), a.east_wall_x)
