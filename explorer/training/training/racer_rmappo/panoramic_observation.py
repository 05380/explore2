"""Spatially balanced clearance views from the current observed map only.

Experimental candidate proposal, not an action selector. Keep a per-position
heading budget so predicted gain at one location cannot consume every slot.
Ordinary frontier/route poses retain the remaining slots; no target sequence,
scene geometry, future depth or task-region partition is accepted here.
"""
from dataclasses import replace
import itertools
import math
import numpy as np
from .active_observation import missing_clearance_support,first_unknown_cells_many
from .exploration_planning import ObservationPose


def boundary_position_indices(points, max_positions):
    """Connected cells at diagonal extrema, then farthest-point completion."""
    if len(points)==0:return []
    center=points.mean(axis=0)
    chosen=[]
    for direction in itertools.product((-1,1),repeat=3):
        index=int(np.argmax((points-center)@np.asarray(direction)))
        if index not in chosen:chosen.append(index)
        if len(chosen)==max_positions:return chosen
    while len(chosen)<min(max_positions,len(points)):
        distances=np.min(np.sum((points[:,None]-points[chosen][None,:])**2,axis=-1),axis=1)
        distances[chosen]=-1
        chosen.append(int(np.argmax(distances)))
    return chosen


def augment_panorama_views(snapshot,batch,position,camera,safe,clearance_m,
                           history,now,cooldown_s=0.,max_views=56,max_positions=8,
                           local_route_m=8.,bounds=None,subvoxel_offset_fraction=.48,
                           view_memory=None,clearance_mode='whole_voxel_euclidean',continuous_start_recovery=False,
                           reachable=None,view_cache=None):
    if batch.episode_id!=snapshot.episode_id or batch.map_revision!=snapshot.revision:
        raise ValueError('candidate snapshot identity mismatch')
    if not 0<max_views<len(batch.slots) or max_positions<1:
        raise ValueError('invalid panorama candidate budget')
    if not math.isfinite(subvoxel_offset_fraction) or not 0<=subvoxel_offset_fraction<.5:
        raise ValueError('subvoxel offset must remain strictly inside a certified voxel')
    weights,parents,distances,eligible=missing_clearance_support(
        snapshot,safe,position,clearance_m,bounds,clearance_mode,continuous_start_recovery,reachable)
    audit=dict(selection='spatial_panorama_v1',unknown_support_cells=len(weights),
        expandable_neighbor_cells=eligible,reachable_safe_voxels=len(parents),generated_views=0,
        sampled_positions=0,selected_views_per_position=[])
    if not weights or not parents:return batch,{},audit
    cells=sorted(cell for cell in parents if distances[cell]<=local_route_m)
    if not cells:return batch,{},audit
    points=np.array([snapshot.spec.center(cell) for cell in cells]);center=points.mean(axis=0)
    raw_groups=[];features={}
    def utility(pose,hits):
        reliability=(view_memory.weights(snapshot,pose,hits) if view_memory is not None else dict.fromkeys(hits,1.))
        return dict(clearance_support_score=sum(weights.get(c,0.)*reliability[c] for c in hits),
            raw_clearance_support_score=sum(weights.get(c,0.) for c in hits),
            clearance_support_hits=sum(c in weights for c in hits))
    for index in boundary_position_indices(points,max_positions):
        cell=cells[index];shifted=points[index]+np.sign(points[index]-center)*subvoxel_offset_fraction*snapshot.spec.resolution
        if bounds is not None:shifted=np.clip(shifted,bounds[0],bounds[1])
        if snapshot.spec.index(shifted)!=cell:continue
        route_length=distances[cell]+float(np.linalg.norm(shifted-points[index]))
        if route_length>local_route_m:continue
        group=[]
        for direction in range(8):
            yaw=-math.pi+direction*math.pi/4;point=tuple(shifted)
            if any(now-h['time_s']<cooldown_s and math.dist(point,h['position_m'])<.6 and
                   abs(math.atan2(math.sin(yaw-h['yaw_rad']),math.cos(yaw-h['yaw_rad'])))<.4 for h in history):continue
            pose=ObservationPose('pv_'+'_'.join(map(str,(*cell,direction))),point,yaw,route_length,'clearance_view',cell)
            group.append(pose)
        if group:raw_groups.append(group)
    raw_poses=[pose for group in raw_groups for pose in group]
    for pose,hits in zip(raw_poses,first_unknown_cells_many(
            snapshot,raw_poses,camera,cache=view_cache)):
        features[pose.candidate_id]=utility(pose,hits)
    groups=[]
    for group in raw_groups:
        group=[pose for pose in group if features[pose.candidate_id]['clearance_support_score']>0]
        group.sort(key=lambda p:(-features[p.candidate_id]['clearance_support_score'],p.candidate_id))
        if group:groups.append(group)
    # Round-robin is a proposal quota, not a flight order. The actor sees all
    # retained poses simultaneously and remains free to select any valid slot.
    selected=[];counts=[0]*len(groups)
    while len(selected)<max_views:
        progressed=False
        for i,group in enumerate(groups):
            if counts[i]<len(group):
                selected.append(group[counts[i]]);counts[i]+=1;progressed=True
                if len(selected)==max_views:break
        if not progressed:break
    if not selected:return batch,{},audit
    def key(p):return (p.position_m,round(math.atan2(math.sin(p.yaw_rad),math.cos(p.yaw_rad)),8))
    extra_keys={key(p) for p in selected}
    ordinary=[p for p in batch.slots if p is not None and key(p) not in extra_keys][:len(batch.slots)-len(selected)]
    for pose,hits in zip(ordinary,first_unknown_cells_many(
            snapshot,ordinary,camera,cache=view_cache)):
        features[pose.candidate_id]=utility(pose,hits)
    slots=tuple(ordinary+selected)+(None,)*(len(batch.slots)-len(ordinary)-len(selected))
    features={p.candidate_id:features[p.candidate_id] for p in slots if p is not None}
    audit.update(generated_views=len(selected),sampled_positions=len(groups),selected_views_per_position=counts,
                 ordinary_views=len(ordinary))
    return replace(batch,batch_id=batch.batch_id+':panorama_v1',slots=slots),features,audit
