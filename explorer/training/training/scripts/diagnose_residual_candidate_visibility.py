#!/usr/bin/env python3
"""Compare sparse and fusion-grid predicted rays at archived legal candidates.

Uses the causal observed map and actual recorded pose slots. Dense ray tests
are geometric predictions, never a replacement for a native depth capture.
Only late free-choice decisions with <=8 unresolved assigned cells are tested.
"""
import argparse,bisect,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.exploration_planning import ObservationPose,clearance_mask
from racer_rmappo.active_observation import first_unknown_cells
from racer_rmappo.region_tasks import TaskGrid,RegionAssignment
from racer_rmappo.native_trajectory import VehicleLimits
from racer_rmappo.residual_views import propose_residual_views


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.directory/'report.json').read_text());task=r['task_config'];mc=task['map']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    grid=TaskGrid(spec,task['region_tasks']['grid_shape']);camera=r['config']['camera']
    frames=r['frames'];times=[f['stamp']['time_s'] for f in frames];rows=[];max_error=0.
    limits=VehicleLimits.from_config(r['vehicle']);pc=task['planning']
    clearance=limits.obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['reference_flight_bounds']['lower_m'],r['reference_flight_bounds']['upper_m'])
    with np.load(a.directory/'comparison_observations.npz') as observations:
        for i,d in enumerate(r['decisions']):
            if d['time_s']<60 or not any(d['action_mask'][:-2]):continue
            f=frames[bisect.bisect_right(times,d['time_s']+1e-8)-1]
            with np.load(a.directory/f['depth_evidence_path']) as data:
                snapshot=MapSnapshot(spec,d['episode_id'],int(data['map_revision_after']),float(data['time_s']),
                    data['state_after'],data['sensor_seen_after'],data['trusted_launch'])
            assert snapshot.revision==d['batch']['map_revision']
            raw=next(v['assignment'] for v in r['assignments'] if v['assignment']['episode_id']==snapshot.episode_id)
            assignment=RegionAssignment(**dict(raw,task_ids=tuple(raw['task_ids'])));mask=grid.mask(assignment)
            residual=set(map(tuple,np.argwhere(mask&((snapshot.state==-1)|~snapshot.sensor_seen))))
            if not 0<len(residual)<=8:continue
            assert str(observations['batch_id'][i])==d['batch']['batch_id']
            choices=[]
            for j,rawpose in enumerate(d['batch']['slots']):
                if not rawpose or not d['action_mask'][j]:continue
                pose=ObservationPose(**rawpose)
                sparse=first_unknown_cells(snapshot,pose,camera,stride=80)
                sparse_task={c for c in sparse if mask[c]}
                error=abs(float(observations['candidates'][i,j,17])-len(sparse_task)/64.)
                max_error=max(max_error,error)
                dense=first_unknown_cells(snapshot,pose,camera,stride=task['sensor']['pixel_stride'])
                dense_task={c for c in dense if mask[c]}
                choices.append(dict(index=j,candidate_id=pose.candidate_id,source=pose.source,
                    sparse_task_hits=len(sparse_task),fusion_grid_task_hits=len(dense_task),
                    sparse_residual_hits=sorted(sparse_task&residual),fusion_grid_residual_hits=sorted(dense_task&residual)))
            selected=int(observations['action'][i]);row=dict(step=i+1,time_s=d['time_s'],
                unresolved_cells=len(residual),all_task_cells_seen=bool(np.all(snapshot.sensor_seen[mask])),
                valid_candidates=len(choices),sparse_positive_candidates=sum(c['sparse_task_hits']>0 for c in choices),
                fusion_grid_positive_candidates=sum(c['fusion_grid_task_hits']>0 for c in choices),selected_action=selected,
                selected_candidate=next((c for c in choices if c['index']==selected),None),candidates=choices)
            safe=clearance_mask(snapshot,clearance,bounds,mode=pc['clearance_mode'])
            position=r['comparison_records'][i]['diagnostic']['position_m']
            proposals,proposal_audit=propose_residual_views(snapshot,mask,position,safe,camera,
                clearance_m=clearance,bounds=bounds,local_route_m=pc['local_route_m'],
                continuous_start_recovery=pc['continuous_start_recovery'],fusion_stride=task['sensor']['pixel_stride'])
            row['prototype']=proposal_audit
            row['prototype_poses']=[dict(position_m=p.position_m,yaw_rad=p.yaw_rad,path_length_m=p.path_length_m,
                target_index=p.frontier_index) for p in proposals]
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='candidates'}),flush=True)
    result=dict(scope=__doc__,source=str(a.directory.resolve()),
        report_sha256=hashlib.sha256((a.directory/'report.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sparse_feature_replay_max_error=max_error,sparse_feature_replay_passed=bool(rows) and max_error<1e-7,
        tested_free_choices=len(rows),dense_only_opportunities=sum(c['sparse_positive_candidates']==0 and c['fusion_grid_positive_candidates']>0 for c in rows),
        no_dense_opportunities=sum(c['fusion_grid_positive_candidates']==0 for c in rows),rows=rows)
    result['prototype_restored_missing_choices']=sum(c['fusion_grid_positive_candidates']==0 and c['prototype']['proposal_count']>0 for c in rows)
    result['prototype_sha256']=hashlib.sha256((ROOT/'training/racer_rmappo/residual_views.py').read_bytes()).hexdigest()
    (a.output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    raise SystemExit(0 if result['sparse_feature_replay_passed'] else 2)


if __name__=='__main__':main()
