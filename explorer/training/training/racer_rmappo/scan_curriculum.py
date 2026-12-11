"""C0: choose a view heading at the episode's observed-safe initial position.

This deliberately trains active observation before translation. The 64+2
policy interface, real depth, map, reward, certified planner and physics stay
in use. No scene geometry, teacher ranking, or scripted action order enters
this candidate generator. It does not establish outward exploration ability.
"""
import math
from .exploration_planning import CandidateBatch,ObservationPose,astar,Route,_certified_start_segment
from .active_observation import first_unknown_cells,missing_clearance_support


def stationary_scan_route(snapshot,position,anchor,clearance_m,bounds):
    """C0 direct return/hold, certified against observed unknown/occupied cells.

    Generic voxel A* may insert a voxel-center waypoint even at an identical
    start and goal. A scan-only task must not acquire that artificial detour.
    Full dynamics and tracking certification still follows in plan_bspline.
    """
    if not _certified_start_segment(snapshot,position,anchor,clearance_m,bounds):
        return Route('BLOCKED_OR_UNKNOWN',snapshot.revision)
    return Route('OK',snapshot.revision,(tuple(position),tuple(anchor)),math.dist(position,anchor))


def stationary_scan_candidates(snapshot,position,anchor,camera,safe,clearance_m,*,
        drone_id,batch_sequence,bounds,continue_valid=False,slots=64,headings=8,
        clearance_mode='whole_voxel_euclidean',continuous_start_recovery=True,direct_anchor=False):
    if slots!=64 or headings not in (4,8):raise ValueError('C0 requires 64 slots and 4 or 8 headings')
    anchor=tuple(float(v) for v in anchor)
    route=(stationary_scan_route(snapshot,position,anchor,clearance_m,bounds) if direct_anchor else
        astar(snapshot,position,anchor,clearance_m,bounds,safe=safe,continuous_start_recovery=continuous_start_recovery))
    poses=[];features={}
    if route.status=='OK':
        weights,_,_,_=missing_clearance_support(snapshot,safe,position,clearance_m,bounds,clearance_mode,continuous_start_recovery)
        for i in range(headings):
            pose=ObservationPose(f'c0_heading_{i}',anchor,-math.pi+2*math.pi*i/headings,route.length_m,'clearance_view',snapshot.spec.index(anchor))
            hits=first_unknown_cells(snapshot,pose,camera)
            features[pose.candidate_id]=dict(clearance_support_score=sum(weights.get(c,0.) for c in hits),clearance_support_hits=sum(c in weights for c in hits))
            poses.append(pose)
    version='stationary_scan_v2' if direct_anchor else 'stationary_scan_v1'
    batch=CandidateBatch(f'{snapshot.episode_id}:{drone_id}:{snapshot.revision}:{batch_sequence}:{version}',
        snapshot.episode_id,snapshot.revision,tuple(poses)+(None,)*(slots-len(poses)),bool(continue_valid))
    return batch,features


def local_move_route(snapshot,position,target,clearance_m,bounds,*,safe,continuous_start_recovery=True):
    """Only zero-distance yaw views use a hold; translations retain voxel A*."""
    if math.dist(position,target)<1e-8:
        return stationary_scan_route(snapshot,position,target,clearance_m,bounds)
    return astar(snapshot,position,target,clearance_m,bounds,safe=safe,
        continuous_start_recovery=continuous_start_recovery)


def local_move_candidates(snapshot,position,camera,safe,clearance_m,*,drone_id,
        batch_sequence,bounds,continue_valid=False,slots=64,headings=4,
        radius_m=1.5,min_move_m=.4,max_positions=4,
        clearance_mode='whole_voxel_euclidean',continuous_start_recovery=True):
    """C1a: current yaw views plus up to four nearby reachable XY positions.

    Geometry limits action count; no information ranking, teacher order, scene
    truth, or visited-view removal chooses the actual target. Spatial support
    can grow as the measured map grows. All candidates remain at current z.
    """
    from .exploration_planning import _reachable
    if (slots!=64 or headings not in (4,8) or type(max_positions) is not int or
        not 1<=max_positions<=4 or not math.isfinite(radius_m) or
        not math.isfinite(min_move_m) or not 0<min_move_m<radius_m):
        raise ValueError('invalid local move curriculum geometry')
    spec=snapshot.spec;position=tuple(float(x) for x in position)
    reachable=_reachable(snapshot,safe,position,start_clearance_m=clearance_m if continuous_start_recovery else None,bounds=bounds)[0]
    pool=[]
    for cell in sorted(reachable):
        if cell[2]!=spec.index(position)[2]:continue
        center=spec.center(cell);target=(float(center[0]),float(center[1]),position[2])
        distance=math.dist(position,target)
        if min_move_m<=distance<=radius_m:pool.append((cell,target))
    chosen=[]
    for i in range(max_positions):
        angle=2*math.pi*i/max_positions;dx,dy=math.cos(angle),math.sin(angle)
        # Select a spatially spread representative per direction, independent
        # of predicted information or feedback. PPO selects among all views.
        candidates=[(cell,p) for cell,p in pool if cell not in {c for c,_ in chosen}
            and (p[0]-position[0])*dx+(p[1]-position[1])*dy>0]
        if candidates:
            def score(item):
                _,p=item;x,y=p[0]-position[0],p[1]-position[1]
                return x*dx+y*dy-.35*abs(x*dy-y*dx)
            chosen.append(max(candidates,key=score))
    targets=[('hold',spec.index(position),position)]+[(f'cell_{c[0]}_{c[1]}_{c[2]}',c,p) for c,p in chosen]
    weights,_,_,_=missing_clearance_support(snapshot,safe,position,clearance_m,bounds,clearance_mode,continuous_start_recovery)
    poses=[];features={}
    for identity,cell,target in targets:
        route=local_move_route(snapshot,position,target,clearance_m,bounds,safe=safe,continuous_start_recovery=continuous_start_recovery)
        if route.status!='OK':continue
        for i in range(headings):
            pose=ObservationPose(f'local_move_{identity}_heading_{i}',target,-math.pi+2*math.pi*i/headings,route.length_m,'clearance_view',cell)
            hits=first_unknown_cells(snapshot,pose,camera)
            features[pose.candidate_id]=dict(clearance_support_score=sum(weights.get(c,0.) for c in hits),clearance_support_hits=sum(c in weights for c in hits))
            poses.append(pose)
    batch=CandidateBatch(f'{snapshot.episode_id}:{drone_id}:{snapshot.revision}:{batch_sequence}:local_move_scan_v1',
        snapshot.episode_id,snapshot.revision,tuple(poses)+(None,)*(slots-len(poses)),bool(continue_valid))
    return batch,features
