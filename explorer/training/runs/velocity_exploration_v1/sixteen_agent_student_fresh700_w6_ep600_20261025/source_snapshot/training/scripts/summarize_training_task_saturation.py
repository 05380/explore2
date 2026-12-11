#!/usr/bin/env python3
"""Read complete training episodes' task history; never infer task completion.

Uses saved real depth-map snapshots, fixed assignments and native positions.
UNKNOWN and sensor_seen overlap; historical observation is not map certainty.
This is not an independent physics/depth audit or a fixed-policy evaluation.
"""
import argparse,csv,hashlib,json,math
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
import numpy as np


def summarize(run,output):
    summary=json.loads((run/'summary.json').read_text())
    if not summary['passed'] or summary['status']!='complete':raise ValueError('completed collector segment required')
    horizon=summary['settings']['episode_steps'];workers=summary['collection']['workers']
    if horizon!=360:raise ValueError('current diagnostic expects 360-second training episodes')
    episodes=[];sources={};tails=[]
    for worker in range(workers):
        directory=run/f'worker_{worker}';raw=(directory/'report.json').read_bytes();sources[str(directory/'report.json')]=hashlib.sha256(raw).hexdigest();r=json.loads(raw);del raw
        task=r['task_config'];mc=task['map'];shape=np.array(mc['shape']);grid=np.array(task['region_tasks']['grid_shape']);origin=np.array(mc['origin']);resolution=mc['resolution']
        blocks=np.indices(shape).reshape(3,-1).T//(shape//grid);ids=np.ravel_multi_index(blocks.T,tuple(grid)).reshape(tuple(shape))
        transitions,frames,traces=defaultdict(list),defaultdict(list),defaultdict(list)
        for t in r['transitions']:transitions[t['episode_id']].append(t)
        for f in r['frames']:frames[f['stamp']['episode_id']].append(f)
        for t in r['trace']:traces[t['episode_id']].append(t)
        for index,ep in enumerate(r['episodes']):
            name=ep['episode_id'];ts=transitions[name]
            if len(ts)!=horizon or not ts[-1]['truncated'] or any(t['terminated'] for t in ts):
                tails.append(dict(worker=worker,episode_id=name,steps=len(ts)));continue
            assignments=[a['assignment'] for a in r['assignments'] if a['assignment']['episode_id']==name]
            if len(assignments)!=1:raise ValueError('fixed assignment required')
            task_ids=assignments[0]['task_ids'];mask=np.isin(ids,task_ids);size=int(mask.sum());fs=frames[name];times=[f['stamp']['time_s'] for f in fs];t0=ep['start_time_s']
            def snapshot(at):
                i=bisect_right(times,at+1e-7)-1
                if i<0:raise ValueError('no past frame')
                frame=fs[i];path=directory/frame['depth_evidence_path']
                with np.load(path) as data:
                    if int(data['map_revision_after'])!=frame['fusion']['revision']:raise ValueError('map revision mismatch')
                    seen=mask & data['sensor_seen_after'];unknown=mask & (data['state_after']==-1)
                    return dict(relative_time_s=times[i]-t0,task_voxels=size,ever_observed=int(seen.sum()),
                        unknown=int(unknown.sum()),unknown_ever_observed=int((unknown&seen).sum()),
                        never_observed=int((mask & ~data['sensor_seen_after']).sum()),source_frame_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            # Use the recorded clock boundary, not nominal t0+N: PhysX's
            # floating time step otherwise selects the preceding sensor frame.
            snaps={str(t):snapshot(t0 if t==0 else ts[t-1]['end_time_s']) for t in (0,60,120,240,360)}
            for key,snap in snaps.items():
                if abs(snap['relative_time_s']-int(key))>.201:raise ValueError('missing boundary frame')
                expected=sum(t['assigned_new_sensor_voxels'] for t in ts[:int(key)])
                if expected!=snap['ever_observed']-snaps['0']['ever_observed']:raise ValueError('task history and transition ledger disagree')
            physical=[s for row in traces[name] for s in row['substeps']]
            entry=None;east_start=None;longest=0.;max_x=-math.inf;east_boundary=mc['surveyed_launch_max_m'][0]
            for s in physical:
                p=np.asarray(s['position_m']);idx=np.floor((p-origin)/resolution).astype(int)
                if entry is None and np.all(idx>=0) and np.all(idx<shape) and mask[tuple(idx)]:entry=s['time_s']-t0
                max_x=max(max_x,float(p[0]))
                if p[0]>east_boundary:
                    if east_start is None:east_start=s['time_s']
                    longest=max(longest,s['time_s']-east_start)
                else:east_start=None
            before=snapshot(t0+entry) if entry is not None else None
            initial=snaps['0']['ever_observed'];final=snaps['360']['ever_observed'];reward_parts={k:sum(t['reward_components'].get(k,0.) for t in ts) for k in {k for t in ts for k in t['reward_components']}}
            episodes.append(dict(worker=worker,episode_id=name,episode_index=index,
                cumulative_steps=summary['initial_train_steps']+(index+1)*horizon*workers,steps=len(ts),
                task_voxels=size,task_observed_60=snaps['60']['ever_observed'],task_observed_final=final,
                task_unknown_final=snaps['360']['unknown'],task_unknown_ever_observed_final=snaps['360']['unknown_ever_observed'],
                final_task_information_fraction_seen_by_60=(snaps['60']['ever_observed']-initial)/(final-initial) if final>initial else None,
                first_task_entry_s=entry,task_observed_before_entry=before['ever_observed'] if before else None,
                maximum_actual_x_m=max_x,continuous_east_outside_s=longest,
                total_new_voxels=sum(t['new_sensor_voxels'] for t in ts),tail_new_voxels=sum(t['new_sensor_voxels'] for t in ts[-120:]),
                tail_task_new_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts[-120:]),
                tail_new_connected_cells=sum(t['first_certified_cells_this_step'] for t in ts[-120:]),
                episode_return=sum(t['reward'] for t in ts),reward_parts=reward_parts,snapshots=snaps))
        del r,transitions,frames,traces
    groups=[]
    for step in sorted({e['cumulative_steps'] for e in episodes}):
        rows=[e for e in episodes if e['cumulative_steps']==step]
        groups.append(dict(cumulative_steps=step,episodes=len(rows),entered_task=sum(e['first_task_entry_s'] is not None for e in rows),
            east_half_m=sum(e['maximum_actual_x_m']>=east_boundary+.5 for e in rows),
            no_tail_task_gain=sum(e['tail_task_new_voxels']==0 for e in rows),
            **{'mean_'+k:sum(e[k] for e in rows)/len(rows) for k in ('task_observed_60','task_observed_final','task_unknown_final','total_new_voxels','tail_new_voxels','tail_task_new_voxels','tail_new_connected_cells','continuous_east_outside_s','episode_return')}))
    output.mkdir(parents=True,exist_ok=False)
    result=dict(schema='training_task_saturation_v1',saved_training_steps=summary['cumulative_train_steps'],full_episodes=len(episodes),excluded_tails=tails,
        groups=groups,episodes=episodes,source_report_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope=__doc__,learning_improvement_proven=False,task_completion_proven=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (output/'groups.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(groups[0]));writer.writeheader();writer.writerows(groups)
    print(json.dumps(dict(saved_training_steps=result['saved_training_steps'],full_episodes=len(episodes),groups=groups),indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();summarize(a.run,a.output)
