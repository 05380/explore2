#!/usr/bin/env python3
"""Read-only layout proposal audit; not map initialization or swarm validation."""
import argparse,importlib.util,itertools,json,math
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    # Use the verified physical limits rather than duplicating a vehicle size.
    import sys
    sys.path.insert(0,str(ROOT/'training'))
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.planned_scene_layout import footprint_aabb
    limits=VehicleLimits.from_config(vehicle);tracking=.15
    spacing=math.ceil((limits.peer_center_distance(limits.radius)+2*tracking)*10)/10
    axis=(np.arange(4)-1.5)*spacing
    positions=np.array([(x,y,2.5) for x in axis for y in axis])
    spec=importlib.util.spec_from_file_location('planned_preview',ROOT/'training/scripts/preview_isaac_planned_site.py')
    preview=importlib.util.module_from_spec(spec);spec.loader.exec_module(preview)
    cfg=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout=preview.make_layout(cfg)
    obstacles=[]
    for i,h in enumerate(layout['buildings']):
        height=h['eaves']+cfg['house_roof_rise_m']
        x,y,width,depth=footprint_aabb(h,.65)
        obstacles.append((f'house_{i}',[x,y,height/2],[width,depth,height]))
    for i,t in enumerate(layout['trees']):
        obstacles.append((f'tree_{i}',[t['x'],t['y'],t['height']/2],[2*t['radius'],2*t['radius'],t['height']]))
    for i,w in enumerate(layout['walls']):
        x,y,width,depth=footprint_aabb(w)
        obstacles.append((f'wall_{i}',[x,y,w['height']/2],[width,depth,w['height']]))
    required=limits.obstacle_center_distance+tracking
    issues=[]
    for i,p in enumerate(positions):
        for name,center,size in obstacles:
            distance=float(np.linalg.norm(np.maximum(np.abs(p-center)-np.array(size)/2,0)))
            if distance<required:
                issues.append(dict(drone_index=i,position_m=p.tolist(),obstacle=name,
                    conservative_center_clearance_m=distance,required_center_clearance_m=required))
    result=dict(schema='central_launch_layout_proposal_audit',world='existing presentation preview only',
        native_flight_verified=False,preview_modified=False,surveyed_prior_enlarged=False,
        note='AABB violations require layout review; they are conservative and do not establish exact mesh collision. The proposed reserved square is a static geometric bound, not a surveyed free map or flight validation.',
        requested_peer_surface_gap_m=limits.peer_gap,tracking_margin_per_drone_m=tracking,
        required_peer_center_distance_m=limits.peer_center_distance(limits.radius)+2*tracking,
        grid_shape=[4,4],proposed_spacing_m=spacing,proposed_positions_m=positions.tolist(),
        minimum_peer_surface_gap_m=spacing-2*limits.radius,
        horizontal_center_span_m=float(np.ptp(axis)),
        proposed_obstacle_free_square_side_m=float(np.ptp(axis)+2*required),
        conservative_obstacle_clearance_issues=issues)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
