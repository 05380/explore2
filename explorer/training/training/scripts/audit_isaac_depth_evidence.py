#!/usr/bin/env python3
"""Replay actual depth fusion and compare same-frame virtual rays with real returns.

Diagnostic only. Does not modify maps used by the policy or infer free space
from an unclassified or invalid measurement. Renderer view matrices use row-vector world-to-camera.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.exploration_mapping import (
    FrameStamp, MapSpec, ObservedVoxelMap, UNKNOWN, OCCUPIED,
    project_depth, ray_cells, rotation_wxyz,
)


from racer_rmappo.camera_projection import intrinsics_from_projection
from racer_rmappo.depth_returns import classify_depth_returns, HIT, MISS, INVALID, render_near_m


def audit(directory):
    report = json.loads((directory / 'report.json').read_text())
    camera, task = report['config']['camera'], report['task_config']
    mc, sc = task['map'], task['sensor']
    spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
    episode = report['frames'][0]['stamp']['episode_id']
    mapper = ObservedVoxelMap(spec, episode, mc.get('classification'))
    mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'], mc['surveyed_launch_max_m'])
    rows, counts, failures = [], Counter(), []
    prediction_stride = 80
    virtual = np.full((camera['height'], camera['width']), camera['max_depth_m'], np.float32)
    if prediction_stride % sc['pixel_stride']:
        raise ValueError('prediction pixels must be a subset of fused pixels')
    for frame in report['frames']:
        stamp = FrameStamp(**frame['stamp'])
        with np.load(directory / frame['depth_evidence_path']) as d:
            if stamp.episode_id != mapper.episode_id:
                mapper.reset(stamp.episode_id)
                mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'], mc['surveyed_launch_max_m'])
            before = mapper.snapshot()
            pre_matches = (np.array_equal(before.state, d['state_before']) and
                           np.array_equal(before.sensor_seen, d['sensor_seen_before']))
            result = mapper.fuse(d['depth'], d['position'], d['orientation_wxyz'], camera,
                                stamp, kind=sc['kind'], stride=sc['pixel_stride'])
            after = mapper.snapshot()
            exact = (pre_matches and asdict(result) == frame['fusion'] and
                     np.array_equal(after.state, d['state_after']) and
                     np.array_equal(after.sensor_seen, d['sensor_seen_after']))
            if not exact:
                failures.append(stamp.sequence)
            actual = d['depth'][::prediction_stride, ::prediction_stride].ravel()
            starts, ends = project_depth(virtual, d['position'], d['orientation_wxyz'],
                                         camera, 'distance_to_image_plane', prediction_stride)
            causes, predicted = Counter(), set()
            statuses = classify_depth_returns(actual, camera)
            for start, end, depth, status in zip(starts, ends, actual, statuses):
                first = None
                for idx in ray_cells(spec, start, end):
                    if before.state[idx] == OCCUPIED:
                        break
                    if before.state[idx] == UNKNOWN:
                        first = idx
                        break
                if first is None:
                    continue
                predicted.add(first)
                if status == MISS:
                    causes["predicted_ray_confirmed_miss"] += 1
                elif not np.isfinite(depth):
                    causes['predicted_ray_nonfinite_depth'] += 1
                elif depth < camera['min_depth_m']:
                    causes['predicted_ray_below_min'] += 1
                elif depth > camera['max_depth_m']:
                    causes['predicted_ray_above_max'] += 1
                else:
                    causes['predicted_ray_valid_depth'] += 1
            counts.update(causes)
            raw = d['depth']
            returns = classify_depth_returns(raw, camera)
            valid = returns == HIT
            usable = returns != INVALID
            # Check against rendered camera data, not the authored USD parent transform.
            view = d['render_camera_cameraViewTransform'].reshape(4, 4)
            camera_world = np.linalg.inv(view)
            rotation = rotation_wxyz(d['orientation_wxyz'])
            expected_position = d['position'] + rotation @ camera['mount_position_body_m'] + np.asarray(report.get('environment_origin_m',[0.,0.,0.]))
            expected_forward = rotation @ np.asarray(camera['forward_axis_body'])
            position_error = np.linalg.norm(camera_world[3, :3] - expected_position)
            forward_error = np.arccos(np.clip(np.dot(-camera_world[2, :3], expected_forward), -1, 1))
            near_far = d['render_camera_cameraNearFar']
            projection = d['render_camera_cameraProjection'].reshape(4, 4)
            intrinsics = intrinsics_from_projection(projection,camera['width'],camera['height'])
            rows.append(dict(sequence=stamp.sequence, time_s=stamp.time_s, fusion_replay_exact=exact,
                hit_pixels=int(np.count_nonzero(returns == HIT)),
                miss_pixels=int(np.count_nonzero(returns == MISS)),
                invalid_pixels=int(np.count_nonzero(returns == INVALID)),
                usable_pixel_fraction=float(usable.mean()),
                valid_pixel_fraction=float(valid.mean()), valid_fusion_rays=result.valid_rays,
                new_sensor_voxels=result.new_sensor_voxels, predicted_unique_unknown_cells=len(predicted),
                predicted_cells_seen_after_frame=sum(bool(after.sensor_seen[c]) for c in predicted),
                camera_position_error_m=float(position_error), camera_forward_error_rad=float(forward_error),
                rendered_near_far_m=near_far.tolist(),
                **{'rendered_'+k:v for k,v in intrinsics.items()}, **causes))
    summary = dict(scope=__doc__, calibration_contract='fx_fy_cx_cy_pixel_centers_v2', frames=len(rows), exact_fusion_replay=not failures,
        fusion_mismatch_sequences=failures,
        all_invalid_frames=sum(row['usable_pixel_fraction'] == 0 for row in rows),
        no_valid_sampled_ray_frames=sum(row['valid_fusion_rays'] == 0 for row in rows),
        median_valid_pixel_fraction=float(np.median([row['valid_pixel_fraction'] for row in rows])),
        ray_prediction_causes=dict(counts),
        max_camera_position_error_m=max(row['camera_position_error_m'] for row in rows),
        max_camera_forward_error_rad=max(row['camera_forward_error_rad'] for row in rows),
        rendered_near_far_m=rows[0]['rendered_near_far_m'],
        configured_intrinsics={k: camera[k] for k in ('fx', 'fy', 'cx', 'cy')},
        rendered_intrinsics={k: rows[0]['rendered_'+k] for k in ('fx', 'fy', 'cx', 'cy')},
        measured_mission_metrics=report.get('metrics'), stop_reason=report.get('stop_reason'))
    summary['checks'] = dict(
        exact_fusion_replay=summary['exact_fusion_replay'],
        camera_position_aligned=summary['max_camera_position_error_m'] <= 1e-5,
        camera_forward_aligned=summary['max_camera_forward_error_rad'] <= 1e-5,
        rendered_intrinsics_match=all(abs(row['rendered_'+key]-camera[key]) <= 1e-3
                                     for row in rows for key in ('fx', 'fy', 'cx', 'cy')),
        rendered_range_matches=all(np.allclose(row['rendered_near_far_m'],
                                  [render_near_m(camera), camera['max_depth_m']], atol=1e-6)
                                  for row in rows),
        rendering_does_not_advance_physics=report['physics_timing']['render_physics_steps'] == 0,
    )
    summary['passed'] = all(summary['checks'].values())
    (directory/'depth_evidence_audit.json').write_text(json.dumps(summary, indent=2)+'\n')
    (directory/'depth_evidence_frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(json.dumps(summary, indent=2))
    return 0 if summary['passed'] else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    raise SystemExit(audit(parser.parse_args().directory))
