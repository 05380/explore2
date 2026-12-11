#!/usr/bin/env python3
"""Offline corridor diagnostics from recorded real depth and physical traces.

Scene boxes are used only in the exported plot. No output is fed into the
mapper, candidate generator, policy, reward, or controller.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training'))
from racer_rmappo.exploration_mapping import MapSpec, MapSnapshot, FREE, UNKNOWN, OCCUPIED, rotation_wxyz, ray_cells
from racer_rmappo.exploration_planning import clearance_mask, clearance_offsets, _reachable
from racer_rmappo.native_trajectory import VehicleLimits


def analyze(directory):
    report = json.loads((directory / 'report.json').read_text())
    task = report['task_config']
    mc, pc = task['map'], task['planning']
    spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
    frame = report['frames'][-1]
    with np.load(directory / frame['depth_evidence_path']) as data:
        snapshot = MapSnapshot(spec, frame['stamp']['episode_id'], int(data['map_revision_after']),
            float(data['time_s']), data['state_after'], data['sensor_seen_after'], data['trusted_launch'])
    limits = VehicleLimits.from_config(report['vehicle'])
    required = limits.obstacle_center_distance + pc['tracking_margin_m']
    bounds = (report['config']['scene']['flight_bounds_min_m'], report['config']['scene']['flight_bounds_max_m'])
    safe = clearance_mask(snapshot, required, bounds, mode=pc['clearance_mode'])
    parents, _ = _reachable(snapshot, safe, report['trace'][-1]['position_m'],
        start_clearance_m=required if pc.get('continuous_start_recovery') else None, bounds=bounds)
    points = np.array([spec.center(c) for c in parents]).reshape(-1, 3)
    offsets = np.asarray(clearance_offsets(spec.resolution, required, pc['clearance_mode']))
    # Diagnose the immediate +X neighbor of the most advanced connected cell.
    # This is a report-only probe, not a proposed action or presumed free cell.
    bottleneck = None
    if parents:
        cell = max(parents, key=lambda c: (c[0], -abs(spec.center(c)[1]), -abs(spec.center(c)[2]-2.5)))
        neighbor = np.asarray(cell) + (1, 0, 0)
        support = neighbor + offsets
        inside = np.all((support >= 0) & (support < spec.shape), axis=1)
        values = snapshot.state[tuple(support[inside].T)]
        missing = support[inside][values == UNKNOWN]
        bottleneck = dict(probe_cell=neighbor.tolist(), probe_center_m=spec.center(neighbor).tolist(),
            support_out_of_map_cells=int(np.count_nonzero(~inside)),
            support_unknown_cells=len(missing), unknown_cells=missing.tolist(), support_occupied_cells=int(np.sum(values == OCCUPIED)),
            support_free_cells=int(np.sum(values == FREE)),
            unknown_by_height_m=dict(sorted(Counter(str(spec.center(c)[2]) for c in missing).items())),
            interpretation='Unknown support requires additional measurements; occupied support may require a different route.')
    records = report['comparison_records']
    blocks = []
    for begin in range(0, len(records), 30):
        rows = records[begin:begin+30]
        transitions = [r['transition'] for r in rows]
        blocks.append(dict(start_step=begin+1, end_step=begin+len(rows),
            new_sensor_voxels=sum(t['new_sensor_voxels'] for t in transitions),
            first_connected_cells=sum(t['first_certified_cells_this_step'] for t in transitions),
            pose_selections=sum(t['requested']=='POSE' for t in transitions),
            outside_pose_opportunities=sum(r['diagnostic']['valid_outside_launch_count']>0 for r in rows),
            max_actual_x_m=max(r['final_position_m'][0] for r in rows),
            max_candidate_excursion_m=max(r['diagnostic']['max_present_excursion_m'] for r in rows),
            max_reachable_excursion_m=max(r['diagnostic']['reachable_max_excursion_m'] for r in rows)))
    substeps = [s for row in report['trace'] for s in row['substeps']]
    coords = np.asarray([s['position_m'] for s in substeps])
    result = dict(scope=__doc__, native_passed=report['passed'], decisions=len(records),
        max_actual_x_m=float(coords[:,0].max()), min_actual_x_m=float(coords[:,0].min()),
        final_connected_cells=len(parents), final_connected_min_m=points.min(0).tolist() if len(points) else None,
        final_connected_max_m=points.max(0).tolist() if len(points) else None,
        potential_east_support_gap=bottleneck, blocks=blocks,
        outward_gate=report['comparison_summary']['outward_gate'],
        learning_improvement_proven=False, area_completion_proven=False)
    (directory / 'corridor_diagnostics.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def analyze_support_visibility(directory, diagnostics):
    """Nearest sampled pixels for finite recorded views; no observability proof."""
    report=json.loads((directory/'report.json').read_text())
    camera=report['config']['camera'];task=report['task_config'];mc=task['map']
    if task['sensor']['kind']!='distance_to_image_plane':
        raise ValueError('support projection requires axial depth')
    gap=diagnostics['potential_east_support_gap']
    cells=[] if gap is None else gap['unknown_cells']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    points=np.asarray([spec.center(c) for c in cells]).reshape(-1,3)
    forward=np.asarray(camera['forward_axis_body'],float);forward/=np.linalg.norm(forward)
    up=np.asarray(camera['up_axis_body'],float);up/=np.linalg.norm(up);right=np.cross(forward,up)
    stride=task['sensor']['pixel_stride'];counts=[Counter() for _ in cells]
    for frame in report['frames']:
        rot=rotation_wxyz(frame['orientation_wxyz'])
        origin=np.asarray(frame['position_m'])+rot@camera['mount_position_body_m']
        local=(points-origin)@rot;axial=local@forward
        eligible=np.flatnonzero((axial>=camera['min_depth_m'])&(axial<=camera['max_depth_m']))
        samples=[]
        for i in eligible:
            u=camera['fx']*float(local[i]@right)/axial[i]+camera['cx']
            v=camera['cy']-camera['fy']*float(local[i]@up)/axial[i]
            if not (0<=u<camera['width'] and 0<=v<camera['height']):continue
            counts[i]['center_in_fov_and_range_views']+=1
            ui=min(int(round(u/stride))*stride,((camera['width']-1)//stride)*stride)
            vi=min(int(round(v/stride))*stride,((camera['height']-1)//stride)*stride)
            samples.append((i,ui,vi))
        if not samples:continue
        with np.load(directory/frame['depth_evidence_path']) as data:
            depth=data['depth']
            for i,u,v in samples:
                d=float(depth[v,u])
                if not np.isfinite(d):counts[i]['nearest_sample_nonfinite']+=1;continue
                if not camera['min_depth_m']<=d<=camera['max_depth_m']:
                    counts[i]['nearest_sample_out_of_range']+=1;continue
                counts[i]['nearest_sample_valid_return']+=1
                counts[i]['valid_return_before_center' if d<axial[i] else 'valid_return_at_or_beyond_center']+=1
                ray=(forward+(u-camera['cx'])/camera['fx']*right-(v-camera['cy'])/camera['fy']*up)@rot.T
                visited=ray_cells(spec,origin+camera['min_depth_m']*ray,origin+d*ray)
                if tuple(cells[i]) in visited:counts[i]['valid_sample_ray_intersects_unknown_cell']+=1
    result=dict(scope='Nearest sampled-pixel analysis of recorded flight; no claim about all continuous poses or all pixels.',
        frame_count=len(report['frames']),probe_cell=gap['probe_cell'] if gap else None,
        unknown_support=[dict(cell=c,center_m=spec.center(c).tolist(),counts=dict(n)) for c,n in zip(cells,counts)],
        map_modified=False,exhaustive_observability_proven=False)
    (directory/'flight_support_visibility.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def plot(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    report = json.loads((directory/'report.json').read_text())
    physical = [s for row in report['trace'] for s in row['substeps']]
    coords = np.asarray([s['position_m'] for s in physical])
    times = np.array([s['time_s'] for s in physical])-report['episodes'][0]['start_time_s']
    records = report['comparison_records']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    ax=axes[0]
    for o in report['task_config']['scene_override']['obstacles']:
        if 'ceiling' in o['name']:continue
        x,y,_=o['position_m'];sx,sy,_=o['size_m']
        ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='#88939c'))
    lo=report['task_config']['map']['surveyed_launch_min_m'];hi=report['task_config']['map']['surveyed_launch_max_m']
    ax.add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],fill=False,edgecolor='#777777',linestyle='--',label='Surveyed launch prior'))
    ax.plot(coords[:,0],coords[:,1],color='#126e82',label='Actual flight')
    ax.scatter(*coords[0,:2],color='#31975e',label='Start',zorder=4)
    ax.scatter(*coords[-1,:2],color='#ba4b45',marker='x',label='End',zorder=4)
    ax.set(xlim=(-4.5,8.5),ylim=(-4.5,4.5),xlabel='x (m)',ylabel='y (m)',title='Native scene and physical path',aspect='equal')
    ax.legend(fontsize=7,loc='lower right')
    ax=axes[1]
    ax.plot(times,coords[:,0],label='Actual x',color='#126e82')
    ax.axhline(2.5,color='#777777',linestyle='--',label='Launch edge')
    ax.axhline(4.,color='#a88045',linestyle=':',label='Door plane')
    ax.axhline(5.,color='#31975e',linestyle='--',label='Far-view gate')
    ax.set(xlabel='Simulated time (s)',ylabel='x (m)',title='Physical outward progress',ylim=(-2.5,6.5))
    ax.legend(fontsize=7)
    ax=axes[2]
    steps=np.arange(1,len(records)+1)
    cells=np.cumsum([r['transition']['first_certified_cells_this_step'] for r in records])
    ax.plot(steps,cells,color='#126e82',label='New connected safe cells')
    ax.set(xlabel='Decision step (1 Hz)',ylabel='Cells',title='Measured support and choices')
    other=ax.twinx()
    other.step(steps,[r['diagnostic']['valid_outside_launch_count'] for r in records],where='post',color='#b56238',alpha=.65,label='Valid outside poses')
    other.set_ylabel('Available outside poses')
    ax.set_ylim(0,max(1.,float(cells.max())*1.1))
    other.set_ylim(0,max(1.,max(r['diagnostic']['valid_outside_launch_count'] for r in records)*1.1))
    h,l=ax.get_legend_handles_labels();h2,l2=other.get_legend_handles_labels();ax.legend(h+h2,l+l2,fontsize=7)
    fig.suptitle('Rule selector, fixed camera 0.2-5 m, 1 m obstacle outer gap | diagnostic only')
    path=directory/'corridor_diagnostics.png';fig.savefig(path,dpi=170);plt.close(fig)
    return path


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--plot',action='store_true')
    parser.add_argument('--support-visibility',action='store_true')
    args=parser.parse_args()
    diagnostics=analyze(args.directory)
    print(json.dumps(diagnostics,indent=2))
    if args.support_visibility:print(json.dumps(analyze_support_visibility(args.directory,diagnostics),indent=2))
    if args.plot:print(plot(args.directory))
