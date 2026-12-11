#!/usr/bin/env python3
"""Supplement a failed box-bound audit with verified native primitive geometry.

Original reports/exit codes remain unchanged. This permits fixed diagnostic
evaluation of saved epoch arms only; it does not promote a training checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
from racer_rmappo.scene_clearance import PROTOCOL, surface_gap_bounds


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def failed(checks): return {k for k, v in checks.items() if not v}


def original_failures_are_only_gap(root, audit, worlds, samples, execution):
    """Narrow historical case: no suppression of another physical/data failure."""
    return bool(len(worlds) == len(samples) == 4 and root['passed'] is False and audit['passed'] is False
        and execution == dict(exit_code=2, native_shutdown_returned=True)
        and root.get('completed_samples') == audit.get('total_samples') == 3072
        and len(root['updates']) == audit.get('native_ppo_updates') == 4
        and failed(root['checks']) == {'native_safety_env_3'}
        and failed(audit['checks']) == {'runtime_passed', 'clean_native_exit', 'env_3_samples_and_rewards', 'control_barrier_evidence'}
        and failed(audit['control_barrier_audit']['checks']) == {'world_3_physical_gate_preserved'}
        and all(failed(r['training_checks']) == ({'obstacle_gap'} if i == 3 else set()) for i, r in enumerate(worlds))
        and all(failed(s['checks']) == ({'native_report_passed'} if i == 3 else set()) for i, s in enumerate(samples))
        and all(not r.get('exception') for r in [root, *worlds]))


def audit_recovery(original, geometry_directory, source_root):
    read = lambda p: json.loads(p.read_text())
    native_path = geometry_directory/'native_geometry/report.json'
    native = read(native_path)
    source_report = original/'epochs6/segment_000/report.json'
    checks = dict(native_geometry=native['passed'] and all(native['checks'].values()),
        native_shutdown='ISAAC_NATIVE_SHUTDOWN_RETURNED' in (geometry_directory/'native_geometry.log').read_text(errors='replace'),
        native_probe_uses_exact_report=native['training_report_sha256'] == sha(source_report),
        original_builder=native['builder_sha256'] == sha(source_root/'training/racer_rmappo/isaac_vector_probe.py'),
        all_32_native_fixtures=len(native['fixtures']) == 32 and all(x['verified'] for x in native['fixtures']),
        all_112_native_rays=len(native['raycasts']) == 112 and all(x['verified'] for x in native['raycasts']))
    arms = []
    for epoch in (4, 6):
        directory = original/f'epochs{epoch}/segment_000'
        root = read(directory/'report.json');audit = read(directory/'vector_ppo_audit.json')
        execution = read(directory/'execution.json')
        worlds = [read(directory/f'env_{i}/report.json') for i in range(4)]
        samples = [read(directory/f'env_{i}/independent_audit.json') for i in range(4)]
        prefix = f'epochs{epoch}_'
        checks[prefix+'original_audit_fingerprint'] = (audit['report_sha256'] == sha(directory/'report.json')
            and audit['auditor_sha256'] == sha(source_root/'training/scripts/audit_vector_candidate_ppo.py'))
        if epoch == 4:
            checks[prefix+'original_integrity'] = root['passed'] and audit['passed'] and all(audit['checks'].values()) and execution == dict(exit_code=0, native_shutdown_returned=True)
        else:
            checks[prefix+'only_original_gap_failure'] = original_failures_are_only_gap(root, audit, worlds, samples, execution)
        rows = []
        for world, report in enumerate(worlds):
            cfg = report['config'];g = report['vehicle']['geometry']
            points = np.array([s['position_m'] for r in report['trace'] for s in r['substeps']])
            radius = np.linalg.norm([g['length_m'], g['width_m'], g['height_m']])/2
            shape_min = float(surface_gap_bounds(points, cfg['scene']['obstacles'], radius).min())
            box_min = float(surface_gap_bounds(points, cfg['scene']['obstacles'], radius, enclosing_box=True).min())
            checks[prefix+f'world{world}_scene_matches_probe'] = cfg['scene'] == read(source_report)['config']['scene']
            checks[prefix+f'world{world}_old_bound_reproduced'] = abs(box_min-report['metrics']['min_actual_surface_gap_lower_bound_m']) < 1e-10
            checks[prefix+f'world{world}_1m_clearance'] = report['vehicle']['clearance']['obstacle_surface_gap_m'] == 1. and shape_min >= 1.
            rows.append(dict(world=world,physical_samples=len(points),old_box_min_m=box_min,primitive_min_m=shape_min,
                report_sha256=sha(directory/f'env_{world}/report.json')))
        checkpoint = directory/'checkpoint_4.pt'
        arms.append(dict(epochs=epoch,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),worlds=rows,
            report_sha256=sha(directory/'report.json'),original_audit_sha256=sha(directory/'vector_ppo_audit.json'),
            original_report_passed=root['passed'],original_exit_code=execution['exit_code']))
    return dict(passed=bool(all(checks.values())),scope=__doc__,protocol=PROTOCOL,checks={k:bool(v) for k,v in checks.items()},
        arms=arms,native_geometry_sha256=sha(native_path),production_promoted=False,new_training_samples=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('original','geometry-directory','source-root','output'): p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args();result = audit_recovery(a.original,a.geometry_directory,a.source_root)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 2)
