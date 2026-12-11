#!/usr/bin/env python3
"""Replay archived depth to explain nearly-complete task cells.

Read-only diagnosis of original maps. Scene truth is never written into a map
or consumed by a policy. Reports end-point distances to the map's lower Z face,
not a ground-truth classification rule.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.exploration_mapping import (
    MapSpec, ObservedVoxelMap, FrameStamp, UNKNOWN, project_depth_rays,
)


def analyze(directory, output):
    output.mkdir(parents=True, exist_ok=False)
    report_path = directory / 'report.json'
    report = json.loads(report_path.read_text())
    task = report['task_config']
    mc, sc, camera = task['map'], task['sensor'], report['config']['camera']
    spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
    grid = tuple(task['region_tasks']['grid_shape'])
    blocks = np.asarray(spec.shape) // grid
    ids = np.ravel_multi_index(tuple(np.indices(spec.shape) // blocks[:, None, None, None]), grid)
    summaries, checks = [], []
    for episode in report['episodes']:
        eid = episode['episode_id']
        statuses = [s for s in report['task_completion_checks'] if s['episode_id'] == eid]
        if not statuses or not .995 <= statuses[-1]['observed_classified_fraction'] < 1:
            continue
        assignment = next(a['assignment'] for a in report['assignments'] if a['assignment']['episode_id'] == eid)
        task_mask = np.isin(ids, assignment['task_ids'])
        frames = [f for f in report['frames'] if f['stamp']['episode_id'] == eid]
        with np.load(directory / frames[-1]['depth_evidence_path']) as data:
            residual = np.argwhere(task_mask & (~data['sensor_seen_after'] | (data['state_after'] == UNKNOWN)))
        mapper = ObservedVoxelMap(spec, eid)
        mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'], mc['surveyed_launch_max_m'])
        cells = {tuple(c): dict(index=c.tolist(), center_m=spec.center(c).tolist(), events=[],
                               boundary_endpoint_z_m=[], endpoint_voxel_z=Counter()) for c in residual}
        mismatches = []
        for frame in frames:
            with np.load(directory / frame['depth_evidence_path']) as data:
                before = mapper.snapshot()
                previous = {c: float(mapper.log_odds[c]) for c in cells}
                stamp = FrameStamp(**frame['stamp'])
                result = mapper.fuse(data['depth'], data['position'], data['orientation_wxyz'], camera,
                                     stamp, kind=sc['kind'], stride=sc['pixel_stride'])
                after = mapper.snapshot()
                exact = (np.array_equal(before.state, data['state_before']) and
                         np.array_equal(before.sensor_seen, data['sensor_seen_before']) and
                         np.array_equal(after.state, data['state_after']) and
                         np.array_equal(after.sensor_seen, data['sensor_seen_after']) and
                         asdict(result) == frame['fusion'])
                if not exact:
                    mismatches.append(stamp.sequence)
                _, ends, hits = project_depth_rays(data['depth'], data['position'], data['orientation_wxyz'],
                                                   camera, sc['kind'], sc['pixel_stride'])
                endpoints = ends[hits]
                hit_indices = np.floor((endpoints-spec.origin)/spec.resolution).astype(int)
                for cell, row in cells.items():
                    # Trace the lower-map-face returns that fall in this XY column.
                    same_xy = np.all(hit_indices[:, :2] == cell[:2], axis=1)
                    boundary = same_xy & (np.abs(endpoints[:, 2]-spec.origin[2]) < .001)
                    row['boundary_endpoint_z_m'].extend(endpoints[boundary, 2].tolist())
                    row['endpoint_voxel_z'].update(map(int, hit_indices[boundary, 2]))
                    now = float(mapper.log_odds[cell])
                    if now != previous[cell]:
                        row['events'].append(dict(sequence=stamp.sequence, time_s=stamp.time_s-episode['start_time_s'],
                            before_log_odds=previous[cell], after_log_odds=now,
                            evidence='occupied' if now > previous[cell] else 'free',
                            classified_state=int(after.state[cell]),
                            boundary_hit_count=int(boundary.sum())))
        for cell, row in cells.items():
            heights = row.pop('boundary_endpoint_z_m')
            row['boundary_endpoint_z_summary_m'] = dict(count=len(heights), minimum=min(heights, default=None),
                maximum=max(heights, default=None))
            row['final_log_odds'] = float(mapper.log_odds[cell])
            row['seen'] = bool(mapper.sensor_seen[cell])
            row['evidence_changes'] = dict(Counter(e['evidence'] for e in row['events']))
            row['classifications_during_evidence_changes'] = dict(Counter(e['classified_state'] for e in row['events']))
        summaries.append(dict(episode_id=eid, frames=len(frames), residual_cells=list(cells.values()),
                              exact_replay=not mismatches, mismatches=mismatches))
        checks.append(not mismatches)
        print(json.dumps(dict(event='RESIDUAL_EPISODE', episode_id=eid, frames=len(frames),
            residual_cells=len(cells), exact_replay=not mismatches)), flush=True)
    result = dict(scope=__doc__, passed=bool(checks) and all(checks), episodes=summaries,
        report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        mapper_sha256=hashlib.sha256((ROOT/'training/racer_rmappo/exploration_mapping.py').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'review.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if analyze(args.directory, args.output)['passed'] else 2)
