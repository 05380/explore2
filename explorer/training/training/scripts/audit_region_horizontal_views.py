#!/usr/bin/env python3
"""Offline visibility of horizontal routing support, on measured maps only.

Predicted first-ray hits are not actual successful sensor observations or
certified executed trajectories. No map mutation, hidden scene or new prior.
"""
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_mask,clearance_offsets,_reachable,NEIGHBORS,generate_candidates,ObservationPose
from racer_rmappo.active_observation import augment_clearance_views,first_unknown_cells
from racer_rmappo.native_trajectory import VehicleLimits


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);args=p.parse_args()
    r=json.loads(args.report.read_text());d=np.load(args.report.parent/'final_map.npz')
    spec=MapSpec(tuple(d['origin']),tuple(d['state'].shape),float(d['resolution']))
    snap=MapSnapshot(spec,'offline_audit',1,0.,d['state'],d['sensor_seen'],d['trusted_launch'])
    pc=r['task_config']['planning'];limits=VehicleLimits.from_config(r['vehicle'])
    required=limits.obstacle_center_distance+pc['tracking_margin_m']
    bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
    camera=r['config']['camera'];position=r['trace'][-1]['position_m']
    safe=clearance_mask(snap,required,bounds,mode=pc['clearance_mode'])
    parents,distances=_reachable(snap,safe,position)
    fringe=set()
    for c in parents:
        for delta in NEIGHBORS:
            if delta[2]:continue
            nxt=tuple(a+b for a,b in zip(c,delta))
            if spec.contains(nxt) and not safe[nxt] and snap.state[nxt]==FREE:fringe.add(nxt)
    offsets=np.array(clearance_offsets(spec.resolution,required,pc['clearance_mode']))
    support=set();eligible=[]
    for c in fringe:
        center=spec.center(c);idx=np.array(c)+offsets
        if np.any(center<bounds[0]) or np.any(center>bounds[1]) or np.any(idx<0) or np.any(idx>=spec.shape):continue
        values=snap.state[tuple(idx.T)]
        if np.any(values==OCCUPIED):continue
        missing={tuple(row) for row in idx[values==UNKNOWN]}
        if missing:support|=missing;eligible.append(dict(cell=list(c),missing=len(missing)))
    batch=generate_candidates(snap,position,slots=64,clearance_m=required,bounds=bounds,
        local_route_m=pc['local_route_m'],standoff_m=pc['frontier_standoff_m'],camera=camera,clearance_mode=pc['clearance_mode'])
    active=r['task_config']['mission']['active_observation']
    batch,_,_=augment_clearance_views(snap,batch,position,camera,safe,required,[],0.,cooldown_s=0.,
        max_views=active['max_views'],max_positions=active['max_positions'],local_route_m=pc['local_route_m'],
        bounds=bounds,subvoxel_offset_fraction=active['subvoxel_offset_fraction'],clearance_mode=pc['clearance_mode'])
    def evaluate(poses):
        union=set();rows=[]
        for pose in poses:
            hits=first_unknown_cells(snap,pose,camera)&support
            union|=hits
            if hits:rows.append(dict(position_m=list(pose.position_m),yaw_rad=pose.yaw_rad,source=pose.source,
                horizontal_support_hits=len(hits),indices=[list(map(int,c)) for c in sorted(hits)]))
        return union,sorted(rows,key=lambda x:-x['horizontal_support_hits'])
    start=time.perf_counter();ordinary=[pose for pose in batch.slots if pose is not None]
    current,current_rows=evaluate(ordinary)
    cells=sorted(c for c in parents if distances[c]<=pc['local_route_m'])
    points=np.array([spec.center(c) for c in cells]);center=points.mean(axis=0)
    pool=[]
    for i,c in enumerate(cells):
        shifted=points[i]+np.sign(points[i]-center)*active['subvoxel_offset_fraction']*spec.resolution
        shifted=np.clip(shifted,bounds[0],bounds[1])
        for point in (points[i],shifted):
            for heading in range(36):
                pool.append(ObservationPose('offline',tuple(point),heading*math.pi/18,distances[c],'diagnostic_dense_view',c))
    dense,dense_rows=evaluate(pool)
    result=dict(scope=__doc__,map_modified=False,horizontal_support_count=len(support),eligible_horizontal_fringe=eligible,
        current_candidate_count=len(ordinary),current_candidate_visible_support=len(current),
        dense_pose_count=len(pool),dense_visible_support=len(dense),additional_visible_support=len(dense-current),
        uncovered_even_in_dense=[list(map(int,c)) for c in sorted(support-dense)],
        current_visible_cells=[list(map(int,c)) for c in sorted(current)],
        dense_visible_cells=[list(map(int,c)) for c in sorted(dense)],
        current_views=current_rows,dense_top_views=dense_rows[:20],wall_s=time.perf_counter()-start)
    (args.report.parent/'horizontal_view_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('current_views','dense_top_views','eligible_horizontal_fringe','current_visible_cells','dense_visible_cells')},indent=2))


if __name__=='__main__':main()
