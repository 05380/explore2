"""Observed-map clearance support views for a fixed forward camera.

Unknown cells that prevent the next routing cell from becoming safe are
observation targets, NEVER marked free by this module. Candidate positions
remain in the existing connected safe graph. No scene geometry is accepted.
"""
from dataclasses import replace
import math
import numpy as np
from .exploration_mapping import FREE, UNKNOWN, OCCUPIED, project_depth, ray_cells, first_unknown_cells_batched
from .exploration_planning import NEIGHBORS, ObservationPose, _reachable, clearance_offsets


def missing_clearance_support(snapshot, safe, position, clearance_m, bounds=None, clearance_mode="cube",
                              continuous_start_recovery=False, reachable=None):
    """Unknown support of adjacent free routing cells; occupied cells disqualify.

    This uses the SAME selected whole-voxel stencil as clearance_mask, including map edges.
    Weights favor finishing small gaps over measuring arbitrary distant unknown.
    """
    spec = snapshot.spec
    if reachable is None:
        parents, distances = _reachable(snapshot, safe, position,
            start_clearance_m=clearance_m if continuous_start_recovery else None, bounds=bounds)
    else:
        parents,distances=reachable
    fringe = set()
    for cell in parents:
        for delta in NEIGHBORS:
            nxt = tuple(a+b for a,b in zip(cell,delta))
            if spec.contains(nxt) and not safe[nxt] and snapshot.state[nxt] == FREE:
                fringe.add(nxt)
    offsets = np.array(clearance_offsets(spec.resolution,clearance_m,clearance_mode),dtype=int)
    weights = {}
    eligible = 0
    for cell in sorted(fringe):
        center=spec.center(cell)
        if bounds is not None and (np.any(center<bounds[0]) or np.any(center>bounds[1])):
            continue
        indices = np.asarray(cell)+offsets
        if np.any(indices<0) or np.any(indices>=spec.shape):
            continue
        block = snapshot.state[tuple(indices.T)]
        if np.any(block==OCCUPIED):
            continue
        missing = indices[block==UNKNOWN]
        if not len(missing):
            continue  # e.g. outside flight bounds; no observation can fix that
        eligible += 1
        for raw in missing:
            key = tuple(int(i) for i in raw)
            weights[key] = weights.get(key,0.)+1./len(missing)
    return weights, parents, distances, eligible


class VirtualViewCache:
    """Per-snapshot virtual ray cache shared by all candidate feature encoders."""
    def __init__(self, snapshot, device=None):
        self.episode_id=snapshot.episode_id;self.revision=snapshot.revision
        self.device=device;self.values={}

    def validate(self,snapshot):
        if self.episode_id!=snapshot.episode_id or self.revision!=snapshot.revision:
            raise ValueError('stale virtual view cache')


def first_unknown_cells(snapshot, pose, camera, stride=80, cache=None):
    key=(tuple(float(v) for v in pose.position_m),float(pose.yaw_rad),int(stride))
    if cache is not None:
        cache.validate(snapshot)
        if key in cache.values:return cache.values[key]
    depth = np.full((camera['height'],camera['width']),camera['max_depth_m'],np.float32)
    quaternion=(math.cos(pose.yaw_rad/2),0.,0.,math.sin(pose.yaw_rad/2))
    starts,ends=project_depth(depth,pose.position_m,quaternion,camera,'distance_to_image_plane',stride)
    result=first_unknown_cells_batched(snapshot.spec,snapshot.state,starts,ends)
    if cache is not None:cache.values[key]=result
    return result


def first_unknown_cells_many(snapshot,poses,camera,stride=80,cache=None):
    """Resolve uncached virtual views together when a vector CUDA device exists."""
    poses=tuple(poses)
    if cache is not None:cache.validate(snapshot)
    results=[None]*len(poses);missing=[];indices=[]
    for index,pose in enumerate(poses):
        key=(tuple(float(v) for v in pose.position_m),float(pose.yaw_rad),int(stride))
        if cache is not None and key in cache.values:results[index]=cache.values[key]
        else:missing.append(pose);indices.append((index,key))
    if missing:
        if cache is not None and cache.device is not None and len(missing)>1:
            from .batched_depth_fusion import first_unknown_cells_many_torch
            values=first_unknown_cells_many_torch(snapshot,missing,camera,stride,cache.device)
        else:
            values=tuple(first_unknown_cells(snapshot,pose,camera,stride) for pose in missing)
        for (index,key),value in zip(indices,values):
            results[index]=value
            if cache is not None:cache.values[key]=value
    return tuple(results)


def augment_clearance_views(snapshot,batch,position,camera,safe,clearance_m,
                            history,now,cooldown_s=30.,max_views=16,max_positions=12,
                            local_route_m=8.,bounds=None,subvoxel_offset_fraction=0.,view_memory=None,clearance_mode="cube",
                            selection="weighted_coverage_v1",continuous_start_recovery=False,reachable=None,view_cache=None):
    """Reserve <=16 of the same 64/32 pose slots, preserving CONTINUE/WAIT.

    Remaining ordinary slots stay in order; a new batch ID makes the change
    explicit. Returns map-only utility features for a diagnostic rule baseline.
    A future policy may consume the same candidates without the rule ranking.
    """
    if selection=='spatial_panorama_v1':
        from .panoramic_observation import augment_panorama_views
        return augment_panorama_views(snapshot,batch,position,camera,safe,clearance_m,history,now,
            cooldown_s=cooldown_s,max_views=max_views,max_positions=max_positions,local_route_m=local_route_m,
            bounds=bounds,subvoxel_offset_fraction=subvoxel_offset_fraction,view_memory=view_memory,
            clearance_mode=clearance_mode,continuous_start_recovery=continuous_start_recovery,
            reachable=reachable,view_cache=view_cache)
    if selection!='weighted_coverage_v1':
        raise ValueError('unknown clearance candidate selection')
    if (batch.episode_id!=snapshot.episode_id or batch.map_revision!=snapshot.revision):
        raise ValueError('candidate snapshot identity mismatch')
    if not 0<max_views<len(batch.slots) or max_positions<1:
        raise ValueError('invalid clearance-view candidate budget')
    if not math.isfinite(subvoxel_offset_fraction) or not 0<=subvoxel_offset_fraction<.5:
        raise ValueError('subvoxel offset must remain strictly inside a certified voxel')
    weights,parents,distances,eligible=missing_clearance_support(snapshot,safe,position,clearance_m,bounds,
        clearance_mode,continuous_start_recovery,reachable)
    audit=dict(unknown_support_cells=len(weights),expandable_neighbor_cells=eligible,
               reachable_safe_voxels=len(parents),generated_views=0)
    if not weights or not parents:
        return batch,{},audit
    cells=sorted(c for c in parents if distances[c]<=local_route_m)
    if not cells:
        return batch,{},audit
    points=np.array([snapshot.spec.center(c) for c in cells])
    chosen=[];minimum=np.full(len(cells),np.inf)
    index=int(np.argmin(np.linalg.norm(points-position,axis=1)))
    for _ in range(min(max_positions,len(cells))):
        chosen.append(index)
        minimum=np.minimum(minimum,np.sum((points-points[index])**2,axis=1))
        minimum[index]=-1.
        index=int(np.argmax(minimum))
    pool=[];raw_pool=[]
    graph_center=points.mean(axis=0)
    for index in chosen:
        cell=cells[index]
        offset=np.sign(points[index]-graph_center)*subvoxel_offset_fraction*snapshot.spec.resolution
        shifted=points[index]+offset
        # Keep the target inside the SAME whole-voxel safety certificate and
        # declared flight bounds. The trajectory is still independently checked.
        if bounds is not None:
            shifted=np.clip(shifted,bounds[0],bounds[1])
        if snapshot.spec.index(shifted)!=cell:
            continue
        point=tuple(shifted)
        route_length=distances[cell]+float(np.linalg.norm(shifted-points[index]))
        if route_length>local_route_m:
            continue
        for direction in range(8):
            yaw=-math.pi+direction*math.pi/4
            if any(now-item['time_s']<cooldown_s and math.dist(point,item['position_m'])<.6
                   and abs(math.atan2(math.sin(yaw-item['yaw_rad']),math.cos(yaw-item['yaw_rad'])))<.4
                   for item in history):
                continue
            pose=ObservationPose('cv_'+'_'.join(map(str,(*cell,direction))),point,yaw,
                                 route_length,'clearance_view',cell)
            raw_pool.append(pose)
    for pose,hits in zip(raw_pool,first_unknown_cells_many(
            snapshot,raw_pool,camera,cache=view_cache)):
        reliability=(view_memory.weights(snapshot,pose,hits) if view_memory is not None
                     else dict.fromkeys(hits,1.))
        raw_score=sum(weights.get(c,0.) for c in hits)
        weighted_hits={c:weights.get(c,0.)*reliability[c] for c in hits}
        score=sum(weighted_hits.values())
        if score>0:pool.append((score,pose,hits,weighted_hits,raw_score))
    # Greedy weighted coverage avoids all slots representing the same gap.
    selected=[];covered=set();features={}
    while pool and len(selected)<max_views:
        index=max(range(len(pool)),key=lambda i:(
            sum(w*(.2 if c in covered else 1.) for c,w in pool[i][3].items()),
            -pool[i][1].path_length_m,pool[i][1].candidate_id))
        score,pose,hits,weighted_hits,raw_score=pool.pop(index)
        selected.append(pose);covered.update(hits)
        features[pose.candidate_id]=dict(clearance_support_score=score,
            raw_clearance_support_score=raw_score,
            clearance_support_hits=sum(c in weights for c in hits))
    if not selected:
        return batch,{},audit
    def pose_key(p):
        return (p.position_m,round(math.atan2(math.sin(p.yaw_rad),math.cos(p.yaw_rad)),8))
    extra_keys={pose_key(p) for p in selected}
    ordinary=[p for p in batch.slots if p is not None and pose_key(p) not in extra_keys][:len(batch.slots)-len(selected)]
    # Score ordinary candidates too: this is not a hard allocation to new views.
    for pose,hits in zip(ordinary,first_unknown_cells_many(
            snapshot,ordinary,camera,cache=view_cache)):
        reliability=(view_memory.weights(snapshot,pose,hits) if view_memory is not None
                     else dict.fromkeys(hits,1.))
        features[pose.candidate_id]=dict(
            clearance_support_score=sum(weights.get(c,0.)*reliability[c] for c in hits),
            raw_clearance_support_score=sum(weights.get(c,0.) for c in hits),
            clearance_support_hits=sum(c in weights for c in hits))
    slots=tuple(ordinary+selected)+(None,)*(len(batch.slots)-len(ordinary)-len(selected))
    audit['generated_views']=len(selected)
    return replace(batch,batch_id=batch.batch_id+':clearance',slots=slots),features,audit
