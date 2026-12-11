#!/usr/bin/env python3
"""Replay outer-map-boundary HIT tolerance; no production changes or learning.

The baseline must exactly reproduce archived maps. Only HIT endpoints just
outside the finite map can acquire an occupied cell; original free traversal,
internal voxel faces, MISS rays, thresholds and completion rules are unchanged.
These are counterfactual maps along recorded trajectories, not closed-loop
results. The tolerance concerns numerical projection, not sensor uncertainty.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import (
    MapSpec, ObservedVoxelMap, FrameStamp, project_depth_rays, _ray_cells_mask,
)
from racer_rmappo.task_completion import TaskCompletionMonitor


def boundary_hit_indices(spec,ends,hits,tolerance_m):
    """Keep original internal faces; clip only HITs within the outer error band."""
    if not np.isfinite(tolerance_m) or not 0 < tolerance_m < spec.resolution/100:
        raise ValueError('small positive numerical tolerance required')
    points=np.array(ends[hits],copy=True)
    lower=np.asarray(spec.origin);upper=spec.upper
    near=np.all((points>=lower-tolerance_m)&(points<=upper+tolerance_m),axis=1)
    outside=np.any((points<lower)|(points>=upper),axis=1)
    selected=near&outside
    # Finite epsilon avoids cancellation when subtracting a nonzero origin.
    points[selected]=np.clip(points[selected],lower+1e-8,upper-1e-8)
    indices=np.floor((points-lower)/spec.resolution).astype(int)
    valid=np.all((indices>=0)&(indices<spec.shape),axis=1)
    return indices[valid],int(np.count_nonzero(selected))


def review(directory):
    report_path=directory/'report.json';report=json.loads(report_path.read_text())
    task=report['task_config'];mc=task['map'];sc=task['sensor'];camera=report['config']['camera']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    coords=np.indices(spec.shape).transpose(1,2,3,0)
    centers=np.asarray(spec.origin)+(coords+.5)*spec.resolution
    grid=tuple(task['region_tasks']['grid_shape']);blocks=np.asarray(spec.shape)//grid
    ids=np.ravel_multi_index(tuple(np.indices(spec.shape)//blocks[:,None,None,None]),grid)
    summaries=[]
    for ep in report['episodes']:
        eid=ep['episode_id'];frames=[f for f in report['frames'] if f['stamp']['episode_id']==eid]
        if not frames:continue
        assignment=next(a['assignment'] for a in report['assignments'] if a['assignment']['episode_id']==eid)
        mask=np.isin(ids,assignment['task_ids'])
        statuses={s['map_revision']:s for s in report['task_completion_checks'] if s['episode_id']==eid}
        variants={}
        for name,tolerance in [('baseline',None),('outer_1um',1e-6),('outer_10um',1e-5)]:
            mapper=ObservedVoxelMap(spec,eid)
            mapper.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m'])
            variants[name]=dict(mapper=mapper,tolerance=tolerance,adjusted_hit_endpoints=0,
                monitor=TaskCompletionMonitor(mapper.snapshot(),mask,task['task_completion']),
                all_classified_frames=0,complete_frames=0,first_complete_s=None,changes_to_baseline=0)
        mismatches=[]
        for frame in frames:
            with np.load(directory/frame['depth_evidence_path']) as data:
                stamp=FrameStamp(**frame['stamp'])
                baseline=variants['baseline']['mapper'];before=baseline.snapshot()
                result=baseline.fuse(data['depth'],data['position'],data['orientation_wxyz'],camera,stamp,
                    kind=sc['kind'],stride=sc['pixel_stride'])
                after=baseline.snapshot()
                if not (np.array_equal(before.state,data['state_before']) and
                        np.array_equal(before.sensor_seen,data['sensor_seen_before']) and
                        np.array_equal(after.state,data['state_after']) and
                        np.array_equal(after.sensor_seen,data['sensor_seen_after']) and asdict(result)==frame['fusion']):
                    mismatches.append(stamp.sequence)
                starts,ends,hits=project_depth_rays(data['depth'],data['position'],data['orientation_wxyz'],
                                                   camera,sc['kind'],sc['pixel_stride'])
                raw_free=_ray_cells_mask(spec,starts,ends)
                for name,v in variants.items():
                    mapper=v['mapper']
                    if name!='baseline':
                        indices,count=boundary_hit_indices(spec,ends,hits,v['tolerance'])
                        occupied=np.zeros(spec.shape,bool);occupied[tuple(indices.T)]=True
                        free=raw_free&~occupied;v['adjusted_hit_endpoints']+=count
                        mapper.log_odds[free]=np.maximum(-2.,mapper.log_odds[free].astype(np.float64)-.4)
                        mapper.log_odds[occupied]=np.minimum(3.5,mapper.log_odds[occupied].astype(np.float64)+.85)
                        mapper.sensor_seen|=free|occupied;mapper.revision+=1;mapper.time_s=stamp.time_s
                    snapshot=mapper.snapshot()
                    known=int(np.count_nonzero(mask&snapshot.sensor_seen&(snapshot.state!=-1)))
                    v['all_classified_frames']+=int(known==mask.sum())
                    # Use recorded settled arrival and actual 5 Hz timestamps.
                    # Initial frame has no completion update in the native log.
                    if snapshot.revision in statuses:
                        current=v['monitor'].update(snapshot,stamp.time_s,
                            arrived=statuses[snapshot.revision]['arrived'],fresh=len(ends)>0)
                        if current['complete']:
                            v['complete_frames']+=1
                            if v['first_complete_s'] is None:v['first_complete_s']=stamp.time_s-ep['start_time_s']
                    v['changes_to_baseline']+=int(np.count_nonzero(snapshot.state!=after.state))
        summary=dict(directory=str(directory.resolve()),report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
            episode_id=eid,frames=len(frames),baseline_exact=not mismatches,mismatches=mismatches,variants={})
        for name,v in variants.items():
            snapshot=v['mapper'].snapshot();missing=mask&(~snapshot.sensor_seen|(snapshot.state==-1))
            summary['variants'][name]={k:val for k,val in v.items() if k not in ('mapper','monitor')}
            summary['variants'][name].update(final_classified_cells=int(mask.sum()-missing.sum()),
                task_cells=int(mask.sum()),unseen_cells=int(np.count_nonzero(mask&~snapshot.sensor_seen)),
                missing_centers_m=centers[missing].tolist())
        summaries.append(summary)
        print(json.dumps(summary),flush=True)
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for directory in a.directories:rows.extend(review(directory))
    passed=bool(rows) and all(r['baseline_exact'] for r in rows)
    result=dict(scope=__doc__,baseline_replays_exact=passed,production_mapping_changed=False,
        training_updates=0,closed_loop_validated=False,episodes=rows,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    raise SystemExit(0 if passed else 2)


if __name__=='__main__':main()
