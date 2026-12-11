#!/usr/bin/env python3
"""Join recorded body motion with map novelty in complete training episodes.

Read-only saved-map diagnosis. It does not replay raw depth or certify physics,
stationary observations, unseen geometry, task completion or policy improvement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(motion):
    result=json.loads((motion/'summary.json').read_text())
    snapshot=json.loads((motion/'source_snapshot.json').read_text())
    if sha(motion/'source_snapshot.json') != result['source_snapshot_sha256']:
        raise ValueError('motion source snapshot changed')
    task=snapshot['contract']['task_config'];settings=snapshot['contract']['settings']
    cycle=task['region_tasks']['training_region_cycle']
    if len(cycle)!=1 or task['region_tasks'].get('diagnostic_eval_transfer'):
        raise ValueError('one fixed responsibility region required')
    mc=task['map'];region=task['region_tasks']['regions'][cycle[0]]
    cells=np.indices(mc['shape']).reshape(3,-1).T
    centers=np.asarray(mc['origin'])+(cells+.5)*mc['resolution']
    assigned=(np.all(centers>=region['lower'],axis=1)&np.all(centers<region['upper'],axis=1)).reshape(mc['shape'])
    if settings['episode_steps']!=360 or task['planning']['decision_hz']!=1 or task['sensor']['fusion_hz']!=5:
        raise ValueError('360 s, 1 Hz decision, 5 Hz sensor contract required')
    east=mc['surveyed_launch_max_m'][0];far=result['beyond_launch_threshold_x_m']
    rows=[]
    for episode in result['rows']:
        if episode['frame_count']!=1801:raise ValueError('one complete 360 s episode required')
        directory=Path(episode['segment'])/f'worker_{episode["worker"]}'/'depth_frames'
        previous=None;initial=None;initial_prior=None;positions=[];times=[]
        totals=dict(new_voxels=0,assigned_new_voxels=0,new_voxels_at_east_samples=0,
            assigned_new_voxels_at_east_samples=0,new_voxels_at_far_samples=0,
            assigned_new_voxels_at_far_samples=0,east_samples_with_new_voxels=0,
            far_samples_with_new_voxels=0)
        windows=[dict(first_step=i,last_step_exclusive=i+60,new_voxels=0,assigned_new_voxels=0,
                      new_voxels_at_east_samples=0,assigned_new_voxels_at_east_samples=0) for i in range(0,360,60)]
        evidence=hashlib.sha256()
        for local,index in enumerate(range(episode['first_frame'],episode['last_frame']+1)):
            with np.load(directory/f'frame_{index:05d}.npz',allow_pickle=False) as d:
                before=d['sensor_seen_before'];after=d['sensor_seen_after'];prior=d['trusted_launch']
                position=d['position'];time_s=float(d['time_s'])
                if int(d['sequence'])!=index or int(d['map_revision_before'])!=local or int(d['map_revision_after'])!=local+1:
                    raise ValueError('frame reset/sequence mismatch')
                if before.shape!=tuple(mc['shape']) or after.shape!=before.shape or prior.shape!=before.shape:
                    raise ValueError('map dimensions changed')
                if np.any(before & ~after):raise ValueError('nonmonotone observed history')
                if previous is not None and (not np.array_equal(previous,before) or not np.array_equal(initial_prior,prior)):
                    raise ValueError('map evidence or prior discontinuity')
                if not np.array_equal(d['origin'],mc['origin']) or float(d['resolution'])!=mc['resolution']:
                    raise ValueError('map geometry differs from task')
                positions.append(position.copy());times.append(time_s)
                evidence.update(np.asarray([index,time_s,*position],np.float64).tobytes())
                for array in (before,after,prior):evidence.update(array.tobytes())
                previous=after.copy()
                if local==0:
                    initial=after.copy();initial_prior=prior.copy();continue
                new=after & ~before & ~prior
                count=int(new.sum());own=int((new & assigned).sum())
                in_east=position[0]>east;in_far=position[0]>=far
                totals['new_voxels']+=count;totals['assigned_new_voxels']+=own
                for label,inside in [('east',in_east),('far',in_far)]:
                    totals[f'new_voxels_at_{label}_samples']+=count*int(inside)
                    totals[f'assigned_new_voxels_at_{label}_samples']+=own*int(inside)
                    totals[f'{label}_samples_with_new_voxels']+=int(inside and count>0)
                w=windows[(local-1)//300]
                w['new_voxels']+=count;w['assigned_new_voxels']+=own
                w['new_voxels_at_east_samples']+=count*int(in_east)
                w['assigned_new_voxels_at_east_samples']+=own*int(in_east)
        direct=previous & ~initial & ~initial_prior
        if int(direct.sum())!=totals['new_voxels'] or int((direct & assigned).sum())!=totals['assigned_new_voxels']:
            raise ValueError('independent episode-wide deduplication failed')
        metadata=np.column_stack([np.array(times),np.array(positions)])
        if hashlib.sha256(metadata.tobytes()).hexdigest()!=episode['metadata_sha256']:
            raise ValueError('motion metadata changed since plotting')
        rows.append(dict(worker=episode['worker'],episode_id=episode['episode_id'],
            actual_max_x_m=episode['actual_max_x_m'],frames=episode['frame_count'],**totals,windows=windows,
            recorded_fields_sha256=evidence.hexdigest(),direct_deduplication_matches=True))
    return dict(passed=True,source_motion_summary_sha256=sha(motion/'summary.json'),
        source_snapshot_sha256=result['source_snapshot_sha256'],saved_training_steps=result['cumulative_saved_steps'],
        frames=sum(r['frames'] for r in rows),episodes=rows,
        policy_input_modified=False,raw_depth_replayed=False,physics_certified=False,learning_improvement_proven=False,
        scope='Observed-history differences at recorded 5 Hz body poses. Novelty at an east pose can include looking elsewhere and transit; it is not a completed far-view observation or a coverage claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=summarize(args.motion)
    result['script_sha256']=sha(Path(__file__))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({**{k:v for k,v in result.items() if k!='episodes'},'episodes':[{k:v for k,v in r.items() if k!='windows'} for r in result['episodes']]},indent=2))
