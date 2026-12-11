#!/usr/bin/env python3
"""Read-only diagnosis of WAIT, repeated goals and current-root connectivity."""
import argparse
import bisect
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from racer_rmappo.exploration_mapping import MapSpec, MapSnapshot, FREE
from racer_rmappo.exploration_planning import clearance_mask, routing_start, _reachable
from racer_rmappo.native_trajectory import VehicleLimits, ObservedMapGeometry


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(directory):
    report_path = directory/'report.json'
    r = json.loads(report_path.read_text()); gate = json.loads((directory/'evaluation_gate.json').read_text())
    assert gate['passed'] and sha(report_path) == gate['report_sha256']
    ts = r['transitions']; records = r['comparison_records']
    with np.load(directory/'comparison_observations.npz', allow_pickle=False) as data:
        actions, masks = data['action'], data['action_mask'].astype(bool)
        assert np.array_equal(actions, [t['action'] for t in ts])
        wait = actions == masks.shape[1]-1
        optional = wait & masks[:,:-2].any(1)
        forced = wait & (masks.sum(1) == 1)
    waits = [records[i] for i in np.flatnonzero(optional)]
    trailing_wait = 0
    for yes in wait[::-1]:
        if not yes: break
        trailing_wait += 1
    goals = r['goals']
    signature = lambda g: tuple(round(x,6) for x in [*g['pose']['position_m'],g['pose']['yaw_rad']])
    suffix = []
    if goals:
        for g in reversed(goals):
            if signature(g) != signature(goals[-1]): break
            suffix.append(g)
        suffix.reverse()
    since = suffix[0]['start_time_s'] if suffix else float('inf')
    late = [t for t in ts if t['start_time_s'] >= since-1e-8]
    reward = {k:sum(t['reward_components'].get(k,0.) for t in ts) for k in ts[0]['reward_components']}
    assert abs(sum(reward.values())-sum(t['reward'] for t in ts)) < 1e-7
    task=r['task_config'];mc=task['map'];pc=task['planning']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    limits=VehicleLimits.from_config(r['vehicle']);clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    kwargs=dict(start_clearance_m=clearance if pc.get('continuous_start_recovery',False) else None,bounds=bounds)
    frame_times=[f['stamp']['time_s'] for f in r['frames']]
    controls={round(t['time_s'],6):t for t in r['trace']}
    replay=[];frame_hashes={}
    for t in ts[-12:]:
        f=r['frames'][bisect.bisect_right(frame_times,t['end_time_s']+1e-8)-1]
        path=directory/f['depth_evidence_path'];frame_hashes[str(path.resolve())]=sha(path)
        with np.load(path,allow_pickle=False) as d:
            snap=MapSnapshot(spec,f['stamp']['episode_id'],int(d['map_revision_after']),float(d['time_s']),
                             d['state_after'].copy(),d['sensor_seen_after'].copy(),d['trusted_launch'].copy())
        safe=clearance_mask(snap,clearance,bounds,mode=pc['clearance_mode'])
        pos=controls[round(t['end_time_s'],6)]['position_m']
        root=routing_start(snap,safe,pos,**kwargs)
        current=len(_reachable(snap,safe,pos,**kwargs)[0])
        assert current==t['reachability']['current_connected_cells']
        geometry=ObservedMapGeometry(snap)
        replay.append(dict(end_time_s=t['end_time_s'],requested=t['requested'],position_m=pos,
            routing_start=list(root) if root is not None else None,current_connected_cells=current,
            map_free_cells=int(np.count_nonzero(snap.state==FREE)),safe_cells=int(safe.sum()),
            state_sha256=hashlib.sha256(snap.state.tobytes()).hexdigest(),
            actual_observed_map_clearance_m=geometry.clearance(pos,clearance+.1)))
    target=goals[-1]['pose']['position_m'] if goals else None
    target_root=routing_start(snap,safe,target,**kwargs) if target is not None else None
    # This is an offline query at the planned endpoint, NOT new flight evidence.
    target_connected=len(_reachable(snap,safe,target,**kwargs)[0]) if target is not None else None
    result=dict(directory=str(directory.resolve()),mode=gate['summary']['network_action_mode'],
        report_sha256=gate['report_sha256'],gate_sha256=sha(directory/'evaluation_gate.json'),
        action_file_sha256=sha(directory/'comparison_observations.npz'),depth_frame_hashes=frame_hashes,
        wait_decisions=int(wait.sum()),wait_with_valid_pose=int(optional.sum()),forced_wait=int(forced.sum()),
        trailing_wait_steps=trailing_wait,
        optional_wait_probability_range=[min(x['selection']['wait_probability'] for x in waits),
                                         max(x['selection']['wait_probability'] for x in waits)] if waits else None,
        pose_probability_mass_during_optional_wait_range=[min(x['selection']['pose_probability_mass'] for x in waits),
                                                          max(x['selection']['pose_probability_mass'] for x in waits)] if waits else None,
        valid_pose_count_during_optional_wait_range=[min(x['diagnostic']['valid_pose_count'] for x in waits),
                                                   max(x['diagnostic']['valid_pose_count'] for x in waits)] if waits else None,
        suffix_goal_count=len(suffix),suffix_goal_signature=list(signature(goals[-1])) if goals else None,
        suffix_goal_statuses=dict(Counter(g['status'] for g in suffix)),suffix_start_time_s=since if suffix else None,
        suffix_new_voxels=sum(t['new_sensor_voxels'] for t in late),suffix_reward=sum(t['reward'] for t in late),
        suffix_arrival_reward=sum(t['reward_components'].get('candidate_arrival',0.) for t in late),
        reward_components=reward,last_120_steps_new_voxels=sum(t['new_sensor_voxels'] for t in ts[-120:]),
        final_map_replay=replay,final_map_same_state_across_replayed_steps=len({x['state_sha256'] for x in replay})==1,
        required_planning_clearance_m=clearance,required_body_obstacle_clearance_m=limits.obstacle_center_distance,
        endpoint_query=dict(position_m=target,routing_start=list(target_root) if target_root is not None else None,
                            current_connected_cells=target_connected,actual_flight=False),
        scope='Recorded fixed-policy evaluation only. End-of-episode root connectivity is not map size or coverage. '
              'WAIT probabilities and repeated outcomes describe behavior; reward causality requires a matched experiment.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();results=[analyze(x) for x in a.directories]
    out=dict(cases=results,script_sha256=sha(Path(__file__)))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for r in results:
        print(json.dumps({k:v for k,v in r.items() if k not in ('final_map_replay','depth_frame_hashes','reward_components')},indent=2))
