"""Native sensor audit at known-map candidates; never training experience.

Fixed and bounded adaptive sweeps use explicit teleports. Their fused map is an observation union,
not an autonomously obtained map and must not be consumed by a learned policy.
"""
from dataclasses import asdict
import itertools
import math
import numpy as np
import torch
from .active_observation import augment_clearance_views
from .exploration_planning import clearance_mask, generate_candidates, _reachable, ObservationPose

def adaptive_corner_poses(snapshot, reachable, seen):
    """Finite extrema of actual certified cells, never bounding-box corner guesses."""
    if not reachable:
        return []
    cells = sorted(reachable)
    points = np.asarray([snapshot.spec.center(c) for c in cells])
    shift = .48*snapshot.spec.resolution
    poses = []
    for sign in itertools.product((-1., 1.), repeat=3):
        # A nonrectangular component need not contain every bounding-box corner.
        cell = cells[int(np.argmax(points @ np.asarray(sign)))]
        point = snapshot.spec.center(cell) + shift*np.asarray(sign)
        for heading in range(8):
            key = (*np.round(point, 8), heading)
            if key in seen:
                continue
            seen.add(key)
            poses.append(ObservationPose(f'adaptive_{len(seen)}_{heading}', tuple(point),
                heading*math.pi/4, 0., 'diagnostic_adaptive_sweep', cell))
    return poses



def run_viewpoint_diagnostic(probe, cfg, task, mapper, capture, report, limits, output):
    pc = task['planning']
    snapshot = mapper.snapshot()
    initial = probe.telemetry()['position_m']
    bounds = (cfg['scene']['flight_bounds_min_m'], cfg['scene']['flight_bounds_max_m'])
    clearance = limits.obstacle_center_distance + pc['tracking_margin_m']
    safe = clearance_mask(snapshot, clearance, bounds, mode=pc['clearance_mode'])
    batch = generate_candidates(snapshot, initial, slots=pc['slots'],
        clearance_m=clearance, bounds=bounds, local_route_m=pc['local_route_m'],
        standoff_m=pc['frontier_standoff_m'], camera=cfg['camera'], clearance_mode=pc['clearance_mode'])
    active = task['mission']['active_observation']
    batch, _, _ = augment_clearance_views(snapshot, batch, initial, cfg['camera'], safe,
        clearance, [], probe.timing.physics_time_s, cooldown_s=0.,
        max_views=active['max_views'], max_positions=active['max_positions'],
        local_route_m=pc['local_route_m'], bounds=bounds,
        subvoxel_offset_fraction=active.get('subvoxel_offset_fraction', 0.), clearance_mode=pc['clearance_mode'])
    report.update(teleport_diagnostic=True, policy='none', exploration_success_demonstrated=False,
        pass_scope='frozen known-map candidate sensor audit; teleported views, not executed routes or exploration',
        viewpoint_batch=asdict(batch), viewpoint_samples=[])
    initial_reach, _ = _reachable(snapshot, safe, initial)
    poses = list(batch.slots)
    if task.get('viewpoint_audit', {}).get('dense_corner_sweep', False):
        # Cover the eight extrema of the same certified initial component.
        # Selection uses known-map cells only; no fixture geometry is used.
        points = np.asarray([snapshot.spec.center(c) for c in initial_reach])
        shift = .48*snapshot.spec.resolution
        extents = [(points[:,axis].min()-shift,points[:,axis].max()+shift) for axis in range(3)]
        poses = [ObservationPose(f'dense_{i}_{heading}', tuple(point), heading*math.pi/4,
                 0., 'diagnostic_corner_sweep', snapshot.spec.index(point))
                 for i,point in enumerate(itertools.product(*extents)) for heading in range(8)]
        report['viewpoint_batch'] = None
        report['diagnostic_design'] = 'eight extrema of initial known-safe component, eight headings each'
    options = task.get('viewpoint_audit', {})
    rounds = options.get('adaptive_safe_sweep_rounds', 1)
    adaptive = 'adaptive_safe_sweep_rounds' in options
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= 4:
        raise ValueError('adaptive_safe_sweep_rounds must be an integer in [1,4]')
    seen = set()
    planned_count = 0
    report['viewpoint_rounds'] = []
    if adaptive:
        report['diagnostic_design'] = 'up to four finite sweeps of newly certified component extrema, eight headings; no autonomous flight'
        report['pass_scope'] = 'adaptive known-map sensor audit; teleported views, not executed routes or exploration'
        report['viewpoint_batch'] = None
    for round_index in range(rounds):
        snapshot = mapper.snapshot()
        safe = clearance_mask(snapshot, clearance, bounds, mode=pc['clearance_mode'])
        reachable, _ = _reachable(snapshot, safe, initial)
        if adaptive:
            poses = adaptive_corner_poses(snapshot, reachable, seen)
        planned_count += sum(p is not None for p in poses)
        first_sample = len(report['viewpoint_samples'])
        for pose in poses:
            if pose is None:
                continue
            # Recheck after earlier observations in this round as well.
            current = mapper.snapshot()
            current_safe = clearance_mask(current, clearance, bounds, mode=pc['clearance_mode'])
            if not current_safe[current.spec.index(pose.position_m)]:
                raise RuntimeError('diagnostic pose outside currently certified known space')
            probe.set_test_pose(torch.tensor(pose.position_m), pose.yaw_rad)
            state = probe.synchronize_pose_to_renderer(1)
            fusion = capture()
            after = mapper.snapshot()
            after_safe = clearance_mask(after, clearance, bounds, mode=pc['clearance_mode'])
            after_reach, _ = _reachable(after, after_safe, initial)
            index = len(report['viewpoint_samples'])
            row = dict(index=index, round_index=round_index, pose=asdict(pose), frame_sequence=report['frames'][-1]['stamp']['sequence'],
                actual_position_m=state['position_m'], actual_yaw_rad=state['yaw_rad'],
                position_error_m=math.dist(state['position_m'], pose.position_m),
                yaw_error_rad=abs(math.atan2(math.sin(state['yaw_rad']-pose.yaw_rad), math.cos(state['yaw_rad']-pose.yaw_rad))),
                valid_rays=fusion.valid_rays, new_sensor_voxels=fusion.new_sensor_voxels,
                finite=state['finite'], collision=state['collision'], out_of_bounds=state['out_of_bounds'],
                union_reachable_cells=len(after_reach),
                union_reachable_outside_prior=sum(not after.trusted_launch[c] for c in after_reach))
            report['viewpoint_samples'].append(row)
            print(f'VIEWPOINT_AUDIT index={index} round={round_index} valid_rays={fusion.valid_rays} '
                  f'new={fusion.new_sensor_voxels} union_reachable={len(after_reach)}', flush=True)
        report['viewpoint_rounds'].append(dict(round_index=round_index, initial_reachable_cells=len(reachable),
            sampled_views=len(report['viewpoint_samples'])-first_sample,
            final_reachable_cells=report['viewpoint_samples'][-1]['union_reachable_cells'] if report['viewpoint_samples'] else len(reachable)))
        if not poses:
            break
    after = mapper.snapshot()
    np.savez_compressed(output/'diagnostic_union_map.npz', state=after.state, sensor_seen=after.sensor_seen,
        trusted_launch=after.trusted_launch, origin=after.spec.origin, resolution=after.spec.resolution)
    rows = report['viewpoint_samples']
    report['physics_timing'] = probe.timing.report()
    report['checks'].update(all_planned_diagnostic_poses_sampled=len(rows)==planned_count,
        diagnostic_pose_alignment=all(r['position_error_m']<.005 and r['yaw_error_rad']<.005 for r in rows),
        diagnostic_pose_no_contact=all(r['finite'] and not r['collision'] and not r['out_of_bounds'] for r in rows),
        timing=report['physics_timing']['valid'], rendering_no_physics=report['physics_timing']['render_physics_steps']==0)
    report['viewpoint_summary'] = dict(initial_reachable_cells=len(initial_reach), sampled_views=len(rows),
        informative_views=sum(r['valid_rays']>0 for r in rows),
        union_reachable_cells=rows[-1]['union_reachable_cells'],
        union_reachable_outside_prior=rows[-1]['union_reachable_outside_prior'],
        total_new_sensor_voxels_after_initial=sum(r['new_sensor_voxels'] for r in rows),
        autonomous_execution_verified=False, union_map_for_diagnosis_only=True,adaptive_rounds=report['viewpoint_rounds'] if adaptive else None)
    report['passed'] = all(report['checks'].values())
