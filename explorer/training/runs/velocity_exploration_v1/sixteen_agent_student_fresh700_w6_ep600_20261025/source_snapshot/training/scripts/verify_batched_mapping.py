#!/usr/bin/env python3
"""Replay saved Isaac depth with exact map checks and paired fusion-only timings.

No simulator, policy or training is run here. Historical evidence is read-only.
The reference is an explicitly supplied, archived scalar implementation. All
frames check the archived maps; selected frames also compare hidden log odds
and watermark state with the scalar mapper from the same pre-frame state.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo import exploration_mapping as current


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(path):
    name = '_archived_scalar_mapping'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--reference-every', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.reference_every < 1:
        parser.error('--reference-every must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    reference = load_reference(args.reference)
    records, failures, cases = [], [], []
    for directory in args.runs:
        report_path = directory / 'report.json'
        report = json.loads(report_path.read_text())
        mc, sc, camera = report['task_config']['map'], report['task_config']['sensor'], report['config']['camera']
        kwargs = dict(origin=tuple(mc['origin']), shape=tuple(mc['shape']), resolution=mc['resolution'], frame_id=mc['frame_id'])
        mapper = None; case_start = len(records)
        # Every provided report must have been produced by the same scalar source.
        expected_sha = report['source_sha256']['training/racer_rmappo/exploration_mapping.py']
        if expected_sha != sha(args.reference):
            raise ValueError(f'archived scalar source mismatch: {directory}')
        report_hash = sha(report_path)
        for index, frame in enumerate(report['frames']):
            stamp = current.FrameStamp(**frame['stamp'])
            if mapper is None or mapper.episode_id != stamp.episode_id:
                mapper = current.ObservedVoxelMap(current.MapSpec(**kwargs), stamp.episode_id)
                mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'], mc['surveyed_launch_max_m'])
            paired = index % args.reference_every == 0 or index == len(report['frames']) - 1
            if paired:
                scalar = reference.ObservedVoxelMap(reference.MapSpec(**kwargs), mapper.episode_id)
                for name in ('log_odds', 'sensor_seen', 'trusted_launch'):
                    setattr(scalar, name, getattr(mapper, name).copy())
                scalar.revision, scalar.time_s = mapper.revision, mapper.time_s
                scalar._watermarks = mapper._watermarks.copy()
            with np.load(directory / frame['depth_evidence_path']) as data:
                depth, position, orientation = data['depth'], data['position'], data['orientation_wxyz']
                before = mapper.snapshot()
                checks = dict(saved_before_state=np.array_equal(before.state, data['state_before']),
                              saved_before_seen=np.array_equal(before.sensor_seen, data['sensor_seen_before']),
                              saved_prior=np.array_equal(before.trusted_launch, data['trusted_launch']),
                              saved_revision_before=before.revision == int(data['map_revision_before']))
                begin = time.perf_counter()
                result = mapper.fuse(depth, position, orientation, camera, stamp, sc['kind'], sc['pixel_stride'])
                elapsed = time.perf_counter() - begin
                after = mapper.snapshot()
                checks.update(saved_after_state=np.array_equal(after.state, data['state_after']),
                              saved_after_seen=np.array_equal(after.sensor_seen, data['sensor_seen_after']),
                              saved_fusion_result=asdict(result) == frame['fusion'],
                              saved_revision_after=after.revision == int(data['map_revision_after']))
                row = dict(run=directory.name, sequence=stamp.sequence, episode_id=stamp.episode_id,
                           valid_rays=result.valid_rays, batch_fusion_s=elapsed, checks=checks)
                if paired:
                    begin = time.perf_counter()
                    old = scalar.fuse(depth, position, orientation, camera,
                                      reference.FrameStamp(**frame['stamp']), sc['kind'], sc['pixel_stride'])
                    row['scalar_fusion_s'] = time.perf_counter() - begin
                    checks.update(scalar_log_odds=np.array_equal(mapper.log_odds, scalar.log_odds),
                                  scalar_seen=np.array_equal(mapper.sensor_seen, scalar.sensor_seen),
                                  scalar_prior=np.array_equal(mapper.trusted_launch, scalar.trusted_launch),
                                  scalar_watermarks=mapper._watermarks == scalar._watermarks,
                                  scalar_time_revision=(mapper.time_s, mapper.revision) == (scalar.time_s, scalar.revision),
                                  scalar_fusion_result=asdict(result) == asdict(old))
                row['checks'] = {k: bool(v) for k, v in checks.items()}
                records.append(row)
                if not all(checks.values()):
                    failures.append(dict(run=directory.name, sequence=stamp.sequence,
                                         failed=[k for k, v in checks.items() if not v]))
            if (index + 1) % 250 == 0:
                print(f'{directory.name}: {index + 1}/{len(report["frames"])} frames, mismatches={len(failures)}', flush=True)
        assert sha(report_path) == report_hash
        selected = records[case_start:]
        pairs = [r for r in selected if 'scalar_fusion_s' in r]
        scalar_total = sum(r['scalar_fusion_s'] for r in pairs)
        batch_total = sum(r['batch_fusion_s'] for r in pairs)
        cases.append(dict(run=str(directory.resolve()), report_sha256=report_hash, frames=len(selected),
                          paired_scalar_frames=len(pairs), batch_median_s=float(np.median([r['batch_fusion_s'] for r in selected])),
                          paired_scalar_median_s=float(np.median([r['scalar_fusion_s'] for r in pairs])),
                          paired_batch_median_s=float(np.median([r['batch_fusion_s'] for r in pairs])),
                          paired_fusion_speedup=scalar_total / batch_total))
        print(json.dumps(cases[-1]), flush=True)
    result = dict(scope=__doc__, passed=not failures, frames=len(records),
                  paired_scalar_frames=sum(c['paired_scalar_frames'] for c in cases), failures=failures,
                  reference_path=str(args.reference.resolve()), reference_sha256=sha(args.reference),
                  current_mapping_sha256=sha(Path(current.__file__)), verifier_sha256=sha(Path(__file__)),
                  reference_every=args.reference_every, cases=cases, end_to_end_speedup_measured=False)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    print(json.dumps({k: v for k, v in result.items() if k not in ('scope', 'cases')}, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
