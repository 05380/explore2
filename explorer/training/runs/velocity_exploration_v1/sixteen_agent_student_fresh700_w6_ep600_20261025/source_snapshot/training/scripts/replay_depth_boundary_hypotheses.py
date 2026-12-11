#!/usr/bin/env python3
"""Offline numerical hypotheses on recorded rays; no training/map mutations.

The alternative maps reuse old trajectories, so they do not prove closed-loop
completion or safety. Keep current production mapping unchanged until native
matched validation. Snapping experiments use map grid planes, never scene truth.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec, project_depth_rays, _ray_cells_mask


def evidence(spec, starts, ends, hits):
    free = _ray_cells_mask(spec, starts, ends)
    occupied = np.zeros(spec.shape, bool)
    indices = np.floor((ends[hits]-spec.origin)/spec.resolution).astype(int)
    indices = indices[np.all((indices >= 0) & (indices < spec.shape), axis=1)]
    occupied[tuple(indices.T)] = True
    free &= ~occupied
    return free, occupied


def approach_side_grid_snap(spec, starts, ends, hits, tolerance_m=1e-5):
    """Experimental HIT-only endpoint snap within a 10 micrometre band."""
    changed = ends.copy()
    points = ends[hits]
    grid = np.rint((points-spec.origin)/spec.resolution)*spec.resolution+spec.origin
    near = np.abs(points-grid) <= tolerance_m
    # Stay on the incoming-ray side with a finite nudge stable under origin
    # subtraction, which may round away a one-ULP nextafter displacement.
    adjusted = grid + np.sign(starts[hits]-grid)*1e-8
    changed[hits] = np.where(near, adjusted, points)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-segment', type=Path, required=True)
    parser.add_argument('--residual-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for world in (1, 2, 3):
        directory = args.training_segment/f'env_{world}'
        original = json.loads((directory/'report.json').read_text())
        residual = json.loads((args.residual_review/f'env_{world}/review.json').read_text())
        task, camera = original['task_config'], original['config']['camera']
        mc, sc = task['map'], task['sensor']
        spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
        coords = np.indices(spec.shape).transpose(1, 2, 3, 0)
        centers = spec.origin+(coords+.5)*spec.resolution
        region = task['region_tasks']['regions']['east_patch']
        mask = np.all((centers >= region['lower']) & (centers < region['upper']), axis=-1)
        for selected in residual['episodes']:
            eid = selected['episode_id']
            frames = [f for f in original['frames'] if f['stamp']['episode_id'] == eid]
            variants = {name:dict(odds=np.zeros(spec.shape, np.int16 if integer else np.float32),
                seen=np.zeros(spec.shape, bool), integer=integer, history=[])
                for name, integer in [('original', False), ('integer_log_odds', True),
                                     ('hit_grid_snap', False), ('snap_and_integer', True)]}
            replay_exact = True
            for frame in frames:
                with np.load(directory/frame['depth_evidence_path']) as data:
                    starts, ends, hits = project_depth_rays(data['depth'], data['position'], data['orientation_wxyz'],
                                                           camera, sc['kind'], sc['pixel_stride'])
                    normal = evidence(spec, starts, ends, hits)
                    snapped = evidence(spec, starts, approach_side_grid_snap(spec, starts, ends, hits), hits)
                    for name, v in variants.items():
                        free, occupied = snapped if 'snap' in name else normal
                        odds = v['odds'];v['seen'] |= free | occupied
                        if v['integer']:
                            odds[free] = np.maximum(-40, odds[free]-8)
                            odds[occupied] = np.minimum(70, odds[occupied]+17)
                            known = (odds <= -4) | (odds >= 12)
                        else:
                            odds[free] = np.maximum(-2., odds[free].astype(np.float64)-.4)
                            odds[occupied] = np.minimum(3.5, odds[occupied].astype(np.float64)+.85)
                            known = (odds <= -.2) | (odds >= .6)
                        if name == 'original':
                            state = np.full(spec.shape, -1, np.int8)
                            state[data['trusted_launch']] = 0
                            state[v['seen'] & (odds <= -.2)] = 0
                            state[v['seen'] & (odds >= .6)] = 1
                            state[v['seen'] & (odds > -.2) & (odds < .6)] = -1
                            replay_exact &= np.array_equal(state, data['state_after']) and np.array_equal(v['seen'], data['sensor_seen_after'])
                        v['history'].append(int(np.count_nonzero(mask & v['seen'] & known)))
            row=dict(world=world, episode_id=eid, frames=len(frames), baseline_exact=bool(replay_exact), variants={})
            for name, v in variants.items():
                odds=v['odds'];known=((odds <= -4) | (odds >= 12)) if v['integer'] else ((odds <= -.2) | (odds >= .6))
                missing=mask & (~v['seen'] | ~known)
                row['variants'][name]=dict(final_classified_cells=v['history'][-1],
                    max_classified_cells=max(v['history']), unseen_cells=int(np.count_nonzero(mask & ~v['seen'])),
                    all500_frame_count=sum(n==500 for n in v['history']), missing_centers_m=centers[missing].tolist())
            summaries.append(row)
            print(json.dumps(row), flush=True)
    result=dict(scope=__doc__, baseline_replays_exact=all(r['baseline_exact'] for r in summaries),
                mapping_changed_in_production=False, closed_loop_validated=False, episodes=summaries)
    (args.output/'review.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['baseline_replays_exact']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
