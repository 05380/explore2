"""Experimental map-only proposals for a small set of unresolved task cells.

Enabled only by an explicit versioned task configuration. A fixed forward camera may need
several metres of horizontal standoff to observe a low voxel. Search the safe
reachable component rather than a short sphere around each frontier. A proposal
never changes occupancy, allocates a task, or selects the policy's action.
"""
import math
from dataclasses import replace
import numpy as np
from .exploration_mapping import FREE,UNKNOWN,ray_cells,rotation_wxyz
from .exploration_planning import ObservationPose,_reachable,frontier_in_camera_view
from .active_observation import first_unknown_cells


DEFAULT_CONFIG=dict(version='observed_residual_views_v1',max_targets=8,max_views=8,fusion_stride=8)


def validate_config(config):
    if not isinstance(config,dict) or set(config)!=set(DEFAULT_CONFIG) or config['version']!=DEFAULT_CONFIG['version']:
        raise ValueError('unknown residual-view protocol')
    for key in ('max_targets','max_views'):
        if type(config[key]) is not int or not 1<=config[key]<=8:raise ValueError('bounded residual-view budget required')
    if type(config['fusion_stride']) is not int or config['fusion_stride']!=8:
        raise ValueError('residual-view v1 requires the audited 8-pixel fusion grid')
    return config


def propose_residual_views(snapshot,task_mask,position,safe,camera,*,clearance_m,bounds,
                           local_route_m=8.,max_targets=8,max_views=8,
                           continuous_start_recovery=True,fusion_stride=8,reachable=None,view_cache=None):
    mask=np.asarray(task_mask,bool)
    if mask.shape!=snapshot.spec.shape or np.asarray(safe).shape!=mask.shape:
        raise ValueError('map-aligned masks required')
    if max_targets<1 or max_views<1 or fusion_stride<1:raise ValueError('positive budgets required')
    targets=np.argwhere(mask&((snapshot.state==UNKNOWN)|~snapshot.sensor_seen))
    audit=dict(unresolved_cells=len(targets),reachable_cells=0,geometric_options=0,dense_tests=0,
               proposal_count=0,reason='TOO_MANY_RESIDUALS' if len(targets)>max_targets else 'NO_RESIDUALS')
    if not 0<len(targets)<=max_targets:return [],audit
    if reachable is None:
        parents,distances=_reachable(snapshot,safe,position,
            start_clearance_m=clearance_m if continuous_start_recovery else None,bounds=bounds)
    else:
        parents,distances=reachable
    audit.update(reachable_cells=len(parents),reason='NO_VISIBLE_REACHABLE_POSE')
    heading=math.atan2(camera['forward_axis_body'][1],camera['forward_axis_body'][0])
    options=[]
    # Conservative observation prediction: stop at the first non-free voxel.
    # Targeting UNKNOWN is allowed; flying into UNKNOWN is never allowed.
    for raw in targets:
        target=tuple(map(int,raw));center=snapshot.spec.center(target)
        for cell,distance in distances.items():
            if distance>local_route_m or not safe[cell]:continue
            point=snapshot.spec.center(cell);delta=center-point
            if np.linalg.norm(delta[:2])<1e-6:continue
            yaw=math.atan2(delta[1],delta[0])-heading
            yaw=math.atan2(math.sin(yaw),math.cos(yaw))
            if not frontier_in_camera_view(point,yaw,center,camera):continue
            quat=(math.cos(yaw/2),0.,0.,math.sin(yaw/2))
            start=point+rotation_wxyz(quat)@np.asarray(camera['mount_position_body_m'])
            line=ray_cells(snapshot.spec,start,center)
            if any(c!=target and snapshot.state[c]!=FREE for c in line):continue
            options.append((distance,cell,target,yaw))
    options.sort();audit['geometric_options']=len(options)
    selected=[];used=set()
    # Bound dense ray work independently of total reachable component size.
    # Distinct viewpoints first; directions remain target-specific.
    for distance,cell,target,yaw in options:
        if cell in used:continue
        if any(math.dist(snapshot.spec.center(cell),p.position_m)<snapshot.spec.resolution*1.5 for p in selected):continue
        pose=ObservationPose('residual_'+'_'.join(map(str,(*cell,*target))),
            tuple(snapshot.spec.center(cell)),yaw,distance,'task_residual_view',target)
        audit['dense_tests']+=1
        if target not in first_unknown_cells(snapshot,pose,camera,stride=fusion_stride,cache=view_cache):
            if audit['dense_tests']>=max_views*4:break
            continue
        selected.append(pose);used.add(cell)
        if len(selected)>=max_views or audit['dense_tests']>=max_views*4:break
    audit.update(proposal_count=len(selected),reason='PROPOSED' if selected else 'NO_VISIBLE_REACHABLE_POSE')
    return selected,audit


def augment_residual_views(snapshot,batch,features,task_mask,position,safe,camera,**kwargs):
    """Experimental adapter; at most eight of the existing slots are replaced."""
    if (batch.episode_id!=snapshot.episode_id or batch.map_revision!=snapshot.revision):
        raise ValueError('candidate snapshot identity mismatch')
    poses,audit=propose_residual_views(snapshot,task_mask,position,safe,camera,**kwargs)
    if not poses:return batch,features,audit
    if len(poses)>=len(batch.slots):raise ValueError('retain ordinary candidate slots')
    def key(p):return (*p.position_m,round(p.yaw_rad,8))
    task_poses=[p for p in batch.slots if p is not None and p.candidate_id.startswith('task_')]
    # Keep the task-entry quota intact. It is a separate geometry guarantee,
    # particularly before the first settled arrival at the assigned region.
    retained_keys={key(p) for p in task_poses}
    poses=[p for p in poses if key(p) not in retained_keys]
    if not poses:return batch,features,dict(audit,proposal_count=0,reason='ALREADY_OFFERED')
    keys={key(p) for p in poses}
    ordinary=[p for p in batch.slots if p is not None and not p.candidate_id.startswith('task_') and key(p) not in keys]
    capacity=len(batch.slots)-len(task_poses)-len(poses)
    if capacity<0:raise ValueError('task and residual quotas exceed candidate budget')
    slots=tuple(ordinary[:capacity]+task_poses+poses)
    slots+=(None,)*(len(batch.slots)-len(slots))
    updated=dict(features)
    for pose in poses:
        updated[pose.candidate_id]=dict(estimated_unknown_hits=len(first_unknown_cells(snapshot,pose,camera,cache=kwargs.get('view_cache'))))
    return replace(batch,batch_id=batch.batch_id+':residual_views_v1',slots=slots),updated,dict(audit,proposal_count=len(poses))
