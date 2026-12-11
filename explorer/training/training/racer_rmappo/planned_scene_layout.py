"""Seeded irregular presentation layouts; never initializes an observed map.

Conservative horizontal envelopes include roof/apron overhangs and courtyard
walls. Geometry checks reserve the launch square and existing road strips;
they are not a flight, sensor observability, or coverage certificate.
"""
import math
import random


def footprint_aabb(item, extra=0.):
    angle=math.radians(item.get('yaw_deg',0.))
    c,s=abs(math.cos(angle)),abs(math.sin(angle))
    w,d=item['width']+2*extra,item['depth']+2*extra
    return (item['x'],item['y'],c*w+s*d,s*w+c*d)


def rect_gap(a,b):
    return math.hypot(max(abs(a[0]-b[0])-(a[2]+b[2])/2,0.),
                      max(abs(a[1]-b[1])-(a[3]+b[3])/2,0.))


def circle_rect_gap(x,y,r,rect):
    return math.hypot(max(abs(x-rect[0])-rect[2]/2,0.),max(abs(y-rect[1])-rect[3]/2,0.))-r


def roads(cfg):
    sx,sy=cfg['world_size_m'][:2]
    return [(0.,0.,7.,float(sy))]+[(0.,float(y),float(sx),float(cfg['road_width_m'])) for y in cfg['road_y_m']]


def make_irregular_layout(cfg):
    rng=random.Random(int(cfg['seed']));sx,sy=map(float,cfg['world_size_m'][:2]);opt=cfg['random_layout']
    launch=tuple(map(float,opt['launch_clear_size_m']));edge=float(opt['boundary_margin_m'])
    separation=float(opt['obstacle_separation_m']);road_gap=float(opt['road_clearance_m'])
    if min(sx,sy,*launch,separation)<=0 or min(edge,road_gap)<0 or any(a>=b for a,b in zip(launch,(sx,sy))):
        raise ValueError('invalid layout geometry')
    counts=[cfg[k] for k in ('buildings','trees','walls')]
    if any(type(x) is not int or x<0 for x in counts) or counts[2]>counts[0]:raise ValueError('invalid object counts')
    if not 0<=opt['tree_cluster_fraction']<=1 or opt['tree_cluster_sigma_m']<=0 or opt['tree_clusters']<1:raise ValueError('invalid tree clusters')
    road_list=roads(cfg);reserved=(0.,0.,*launch);buildings=[];walls=[];envelopes=[]
    for _ in range(100000):
        if len(buildings)==cfg['buildings']:break
        h=dict(x=rng.uniform(-sx/2,sx/2),y=rng.uniform(-sy/2,sy/2),
            width=rng.uniform(*cfg['house_width_range_m']),depth=rng.uniform(*cfg['house_depth_range_m']),
            eaves=rng.uniform(*cfg['house_eaves_range_m']),palette=rng.randrange(3),yaw_deg=rng.uniform(-180.,180.))
        a=footprint_aabb(h,.65);wall=None;parts=[a]
        if len(buildings)<cfg['walls']:
            angle=math.radians(h['yaw_deg']);offset=h['depth']/2+4.2
            wall=dict(x=h['x']-math.sin(angle)*offset,y=h['y']+math.cos(angle)*offset,
                width=h['width']+2.,depth=.25,height=1.3,yaw_deg=h['yaw_deg'],house_index=len(buildings))
            parts.append(footprint_aabb(wall))
        lo=[min(p[i]-p[i+2]/2 for p in parts) for i in (0,1)]
        hi=[max(p[i]+p[i+2]/2 for p in parts) for i in (0,1)]
        bundle=((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,hi[0]-lo[0],hi[1]-lo[1])
        if any(abs(bundle[i])+bundle[i+2]/2>span/2-edge for i,span in enumerate((sx,sy))):continue
        if rect_gap(bundle,reserved)<=0 or any(rect_gap(bundle,r)<road_gap for r in road_list):continue
        if any(rect_gap(bundle,r)<separation for r in envelopes):continue
        buildings.append(h);envelopes.append(bundle)
        if wall is not None:walls.append(wall)
    if len(buildings)!=cfg['buildings']:raise ValueError('cannot fit houses with declared clearance; reduce density')
    clusters=[(rng.uniform(-.42*sx,.42*sx),rng.uniform(-.42*sy,.42*sy)) for _ in range(opt['tree_clusters'])]
    trees=[]
    for _ in range(200000):
        if len(trees)==cfg['trees']:break
        radius=rng.uniform(*cfg['tree_radius_range_m'])
        if rng.random()<opt['tree_cluster_fraction']:
            cx,cy=rng.choice(clusters);x=rng.gauss(cx,opt['tree_cluster_sigma_m']);y=rng.gauss(cy,opt['tree_cluster_sigma_m'])
        else:x,y=rng.uniform(-sx/2,sx/2),rng.uniform(-sy/2,sy/2)
        if abs(x)+radius>sx/2-edge or abs(y)+radius>sy/2-edge:continue
        if rect_gap((x,y,2*radius,2*radius),reserved)<=0:continue
        if any(circle_rect_gap(x,y,radius,r)<road_gap for r in road_list):continue
        if any(circle_rect_gap(x,y,radius,r)<separation for r in envelopes):continue
        if any(math.hypot(x-t['x'],y-t['y'])-radius-t['radius']<separation for t in trees):continue
        trees.append(dict(x=x,y=y,radius=radius,height=rng.uniform(*cfg['tree_height_range_m']),evergreen=rng.random()<.35,palette=rng.randrange(3)))
    if len(trees)!=cfg['trees']:raise ValueError('cannot fit trees with declared clearance; reduce density')
    layout=dict(buildings=buildings,trees=trees,walls=walls,roads=road_list,
        reserved_launch=dict(center_m=[0.,0.],size_m=list(launch)),generation='irregular_clustered_v1',seed=int(cfg['seed']))
    audit=validate_layout(cfg,layout)
    if not audit['passed']:raise ValueError('generated layout failed geometry checks: '+str(audit))
    layout['geometry_checks']=audit
    return layout


def validate_layout(cfg,layout):
    """Independent post-generation envelope checks, including courtyard walls."""
    sx,sy=cfg['world_size_m'][:2];opt=cfg['random_layout'];edge=opt['boundary_margin_m'];gap=opt['obstacle_separation_m']
    reserved=(0.,0.,*opt['launch_clear_size_m']);rs=roads(cfg)
    rects=[('house',i,footprint_aabb(h,.65)) for i,h in enumerate(layout['buildings'])]
    rects += [('wall',w['house_index'],footprint_aabb(w)) for w in layout['walls']]
    checks=dict(counts=all(len(layout[k])==cfg[k] for k in ('buildings','trees','walls')),
        inside_boundary=True,launch_clear=True,roads_clear=True,obstacle_separation=True)
    min_gap=float('inf')
    for i,(kind,owner,a) in enumerate(rects):
        checks['inside_boundary'] &= abs(a[0])+a[2]/2<=sx/2-edge and abs(a[1])+a[3]/2<=sy/2-edge
        checks['launch_clear'] &= rect_gap(a,reserved)>0
        checks['roads_clear'] &= all(rect_gap(a,r)>=opt['road_clearance_m'] for r in rs)
        for other,peer,b in rects[:i]:
            d=rect_gap(a,b)
            # Same house's courtyard wall can have overlapping AABBs after
            # rotation; they are separated in the house's own coordinates.
            if owner==peer and {kind,other}=={'house','wall'}:continue
            min_gap=min(min_gap,d);checks['obstacle_separation'] &= d>=gap-1e-9
    for i,t in enumerate(layout['trees']):
        x,y,r=t['x'],t['y'],t['radius']
        checks['inside_boundary'] &= abs(x)+r<=sx/2-edge and abs(y)+r<=sy/2-edge
        checks['launch_clear'] &= rect_gap((x,y,2*r,2*r),reserved)>0
        checks['roads_clear'] &= all(circle_rect_gap(x,y,r,a)>=opt['road_clearance_m'] for a in rs)
        ds=[circle_rect_gap(x,y,r,a) for _,_,a in rects]
        ds += [math.hypot(x-u['x'],y-u['y'])-r-u['radius'] for u in layout['trees'][:i]]
        if ds:min_gap=min(min_gap,min(ds));checks['obstacle_separation'] &= min(ds)>=gap-1e-9
    return dict(passed=all(checks.values()),checks=checks,minimum_unrelated_obstacle_envelope_gap_m=min_gap if math.isfinite(min_gap) else None,
        scope='static placement envelopes only; not surveyed free space, sensor reachability, or native flight')


def audit_usd_layout(stage,cfg,layout):
    """Check rendered USD transforms/envelopes; Isaac/pxr required at call time."""
    from pxr import Usd,UsdGeom
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_])
    rows=[];checks=dict(object_counts=True,rendered_envelopes_match=True,launch_clear=True)
    for kind,items,folder,prefix in [('house',layout['buildings'],'Buildings','House'),('tree',layout['trees'],'Trees','Tree'),('wall',layout['walls'],'Walls','Wall')]:
        actual=list(stage.GetPrimAtPath('/World/'+folder).GetChildren()) if items else []
        checks['object_counts'] &= len(actual)==len(items)
        for i,item in enumerate(items):
            path=f"/World/{folder}/{prefix}{i:03d}" if kind=='tree' else f"/World/{folder}/{prefix}{i:02d}"
            prim=stage.GetPrimAtPath(path)
            if not prim:raise ValueError('missing USD object '+path)
            bound=cache.ComputeWorldBound(prim).ComputeAlignedBox();lo=bound.GetMin();hi=bound.GetMax()
            measured=((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,hi[0]-lo[0],hi[1]-lo[1])
            expected=(item['x'],item['y'],2*item['radius'],2*item['radius']) if kind=='tree' else footprint_aabb(item,.65 if kind=='house' else 0.)
            error=max(abs(a-b) for a,b in zip(measured,expected))
            checks['rendered_envelopes_match'] &= error<1e-4
            checks['launch_clear'] &= rect_gap(measured,(0.,0.,*cfg['random_layout']['launch_clear_size_m']))>0
            rows.append(dict(path=path,expected_xy_aabb=expected,measured_xy_aabb=measured,max_error_m=error))
    return dict(passed=all(checks.values()),checks=checks,objects=rows,scope='Actual USD presentation geometry; no flight, collision dynamics, or sensor-map validation')
