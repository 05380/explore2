#!/usr/bin/env python3
"""Test completion detection on archived real Isaac frames, without counterfactual flight claims."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,UNKNOWN
from racer_rmappo.task_completion import TaskCompletionMonitor
from audit_measured_reward import reconstruct_arrivals


def replay(directory,output):
    r=json.loads((directory/'report.json').read_text());mc=r['task_config']['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    shape=tuple(r['task_config']['region_tasks']['grid_shape']);vox=np.asarray(spec.shape)//shape
    ids=np.ravel_multi_index(tuple(np.indices(spec.shape)//vox[:,None,None,None]),shape)
    cfg=dict(version='observed_task_completion_v1',stable_seconds=2.,success_bonus=2.);checks={};episodes=[]
    for ep in r['episodes']:
        name=ep['episode_id'];a=next(a['assignment'] for a in r['assignments'] if a['assignment']['episode_id']==name)
        mask=np.isin(ids,a['task_ids']);cells=np.array(np.unravel_index(a['task_ids'],shape)).T
        lo=np.asarray(spec.origin)+cells*vox*spec.resolution;hi=lo+vox*spec.resolution
        inside=lambda p:bool(np.any(np.all((np.asarray(p)>=lo)&(np.asarray(p)<hi),axis=1)))
        arrivals=reconstruct_arrivals(r,ep,spec,directory=directory)
        times=[e['time_s'] for e in arrivals if inside(e['actual_position_m']) and inside(r['goals'][e['goal_index']]['pose']['position_m'])]
        first=min(times,default=float('inf'));frames=[f for f in r['frames'] if f['stamp']['episode_id']==name]
        monitor=None;since=None;before_revision=None;success=[];match=True
        for i,f in enumerate(frames):
            with np.load(directory/f['depth_evidence_path']) as d:
                snap=MapSnapshot(spec,name,int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch'])
            if monitor is None:
                monitor=TaskCompletionMonitor(snap,mask,cfg);before_revision=snap.revision;continue
            arrived=bool(snap.time_s>first+1e-8);fresh=bool(f['fusion']['accepted'] and f['fusion']['valid_rays']>0)
            actual=monitor.update(snap,snap.time_s,arrived=arrived,fresh=fresh)
            all_classified=bool((snap.sensor_seen[mask]&(snap.state[mask]!=UNKNOWN)).all())
            ready=arrived and fresh and snap.revision>before_revision and all_classified
            if not ready:since=None
            elif since is None:since=snap.time_s
            expected=bool(ready and snap.time_s-since+1e-7>=cfg['stable_seconds'])
            match &= expected==actual['complete'];before_revision=snap.revision
            if actual['complete']:success.append(snap.time_s)
        checks[name+'_independent_detector_agrees']=bool(match)
        checks[name+'_unknown_blocks_completion']=not(actual['unknown_cells']>0 and actual['complete'])
        episodes.append(dict(episode_id=name,first_settled_arrival_time_s=first if times else None,frames_replayed=len(frames)-1,
            completed_at_any_frame=bool(success),final_status=actual))
    result=dict(passed=all(checks.values()),scope=__doc__,native_run_reexecuted=False,completion_config=cfg,checks=checks,episodes=episodes,
        source_directory=str(directory.resolve()),source_report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        detector_sha256=hashlib.sha256((ROOT/'training/racer_rmappo/task_completion.py').read_bytes()).hexdigest())
    output.write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=replay(a.directory,a.output);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
