"""Geometry-only preparation of roofless/outdoor Isaac diagnostic tasks.

This module does not simulate sensors, fill an occupancy map or select actions.
Tree trunks/crowns and the building are visible collision primitives in Isaac.
"""
import copy
import numpy as np


def aabb(obstacle):
    center=np.asarray(obstacle['position_m'],float);half=np.asarray(obstacle['size_m'],float)/2
    return center-half,center+half


def box_gap(lower_a,upper_a,lower_b,upper_b):
    return float(np.linalg.norm(np.maximum(np.maximum(np.asarray(lower_a)-upper_b,np.asarray(lower_b)-upper_a),0.)))


def outdoor_layout(seed,tree_count=4):
    if type(seed) is not int or seed<0:raise ValueError('nonnegative integer layout seed required')
    if type(tree_count) is not int or not 0<=tree_count<=8:raise ValueError('bounded sparse tree count required')
    rng=np.random.default_rng(seed)
    # Reserve the same house footprint in the tree-only/mixed pair, so adding
    # the building cannot silently relocate the trees.
    center=[float(rng.uniform(6.3,7.6)),float(rng.uniform(-2.,2.)),1.8]
    house=dict(name='outdoor_house_0',shape='box',position_m=center,size_m=[3.,2.8,3.6],color=[.65,.55,.42])
    footprints=[(np.asarray(center[:2])-np.array([1.5,1.4]),np.asarray(center[:2])+np.array([1.5,1.4]))]
    trees=[];attempts=0
    while len(trees)<tree_count:
        attempts+=1
        if attempts>5000:raise RuntimeError('could not generate sparse layout with fixed clearance')
        xy=rng.uniform(-7.7,7.7,2);radius=float(rng.uniform(.8,1.05))
        lo,hi=xy-radius,xy+radius
        if box_gap(lo,hi,np.array([-2.5,-2.5]),np.array([2.5,2.5]))<.3:continue
        if any(box_gap(lo,hi,a,b)<3.1 for a,b in footprints):continue
        i=len(trees);diameter=float(rng.uniform(.45,.65))
        trees.append([
            dict(name=f'outdoor_tree_{i}_trunk',shape='cylinder',position_m=[*map(float,xy),1.8],size_m=[diameter,diameter,3.6],color=[.30,.20,.12]),
            dict(name=f'outdoor_tree_{i}_crown',shape='sphere',position_m=[*map(float,xy),3.8],size_m=[2*radius]*3,color=[.18,.40,.14])])
        footprints.append((lo,hi))
    return dict(seed=seed,trees=[o for pair in trees for o in pair],house=house,tree_count=tree_count,
        minimum_between_object_aabb_gap_m=3.1,launch_prior_xy_padding_m=.3)


def validate_scene(task,config):
    obstacles=task['scene_override']['obstacles'];mc=task['map']
    prior_lo=np.asarray(mc['surveyed_launch_min_m'],float);prior_hi=np.asarray(mc['surveyed_launch_max_m'],float)
    spawn=np.asarray(task['scene_override']['spawn_position_m'],float)
    # Whole-voxel launch prior, not just a collision-free center point.
    overlap=[]
    for o in obstacles:
        lo,hi=aabb(o)
        if np.all(lo<prior_hi) and np.all(hi>prior_lo):overlap.append(o['name'])
    checks=dict(unique_primitive_names=len({o['name'] for o in obstacles})==len(obstacles),
        launch_prior_does_not_intersect_obstacle_aabbs=not overlap,
        spawn_inside_launch_prior=bool(np.all(spawn>prior_lo)&np.all(spawn<prior_hi)),
        depth_range_unchanged=config['camera']['min_depth_m']==.2 and config['camera']['max_depth_m']==5.,
        no_synthetic_depth=task['sensor']['kind']=='distance_to_image_plane',
        policy_selects_candidate_poses=task['planning']['slots']==64,
        observed_map_safety=task['planning']['clearance_mode']=='whole_voxel_euclidean',
        dimensions_positive_finite=all(np.isfinite(o['size_m']).all() and min(o['size_m'])>0 and np.isfinite(o['position_m']).all() for o in obstacles))
    return dict(passed=all(checks.values()),checks=checks,launch_prior_overlaps=overlap,
        primitive_count=len(obstacles),scope='Static configuration checks only; native depth, flight and exploration remain unverified.')


def build_cases(base_task,base_config,seed=17,heldout_seed=41):
    if seed==heldout_seed:raise ValueError('heldout layout seed must differ')
    if base_task['candidate_ppo']['episode_steps']!=360 or base_task['comparison']['steps']!=360:
        raise ValueError('full 360-step evaluation contract required')
    obstacles=base_task['scene_override']['obstacles']
    if sum(o['name']=='room_ceiling' for o in obstacles)!=1:raise ValueError('expected one declared ceiling for the paired ablation')
    cases=[]
    def case(name,task,config,kind,metadata):
        config['scene']['obstacles']=copy.deepcopy(task['scene_override']['obstacles'])
        config['scene']['spawn_position_m']=list(task['scene_override']['spawn_position_m'])
        audit=validate_scene(task,config)
        if not audit['passed']:raise ValueError(str(audit))
        cases.append(dict(name=name,kind=kind,task=task,config=config,layout=metadata,static_checks=audit))
    roofless=copy.deepcopy(base_task)
    roofless['scene_override']['obstacles']=[copy.deepcopy(o) for o in obstacles if o['name']!='room_ceiling']
    case('roofless_courtyard',roofless,copy.deepcopy(base_config),'ceiling_removal_only',dict(boundary_walls=4,ceiling=False,trees=0,buildings=0))
    first=outdoor_layout(seed);heldout=outdoor_layout(heldout_seed)
    for name,layout,mixed in [('outdoor_trees',first,False),('outdoor_mixed',first,True),('outdoor_mixed_heldout',heldout,True)]:
        task=copy.deepcopy(base_task);config=copy.deepcopy(base_config)
        task['scene_override']['obstacles']=copy.deepcopy(layout['trees']+([layout['house']] if mixed else []))
        config['scene'].update(size_m=[20.,20.,5.],flight_bounds_min_m=[-9.5,-9.5,.5],flight_bounds_max_m=[9.5,9.5,4.5])
        case(name,task,config,'open_outdoor',dict(seed=layout['seed'],ground_size_m=[20.,20.],
            boundary_walls=0,ceiling=False,trees=layout['tree_count'],buildings=int(mixed),
            geometry='four trunks plus spherical crown proxies; optional solid box building',
            minimum_between_object_aabb_gap_m=layout['minimum_between_object_aabb_gap_m'],heldout=layout['seed']==heldout_seed))
    return cases
