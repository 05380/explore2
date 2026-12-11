"""Bounded continuous exploration baseline, using observed maps only.

The heuristic ranks the same frozen candidate slots that a future PPO actor
will receive. Estimated ray gain is NOT measured coverage or reward. No scene
truth enters ranking, planning, cooldowns or replanning.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
from collections import defaultdict
import math
import time
import numpy as np

from .exploration_mapping import UNKNOWN, OCCUPIED, project_depth, ray_cells, first_unknown_cells_batched
from .observation_attempt import ObservationAttempt
from .exploration_planning import (generate_candidates, astar, clearance_mask,
    ObservationPose, CandidateBatch, _reachable)
from .native_trajectory import ObservedMapGeometry, plan_bspline, plan_braking_trajectory, certify_trajectory, within_flight_bounds


def yaw_error(a, b):
    return abs(math.atan2(math.sin(a-b), math.cos(a-b)))


class WallProfile:
    def __init__(self):
        self.samples = defaultdict(list)

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append(time.perf_counter()-start)

    def report(self):
        return {key: dict(calls=len(values), total_s=sum(values),
                         median_s=float(np.median(values)), p95_s=float(np.quantile(values, .95)),
                         max_s=max(values)) for key, values in self.samples.items()}


def estimated_unknown_hits(snapshot, pose, camera, stride=64):
    """First unknown cells along a sparse virtual camera ray set, with occlusion.

    Rays are geometry queries on a snapshot, not sensor readings. Stop at the
    FIRST unknown/occupied cell; never award unseen geometry behind a wall.
    """
    depth = np.full((camera['height'], camera['width']), camera['max_depth_m'], dtype=np.float32)
    quaternion = (math.cos(pose.yaw_rad/2), 0., 0., math.sin(pose.yaw_rad/2))
    starts, ends = project_depth(depth, pose.position_m, quaternion, camera,
                                'distance_to_image_plane', stride)
    return len(first_unknown_cells_batched(snapshot.spec,snapshot.state,starts,ends))


def rank_candidates(snapshot, batch, position, yaw, camera, history, now, limits,
                    cooldown_s=30., utility_mode="gain_rate", view_memory=None):
    if utility_mode not in ("gain_rate", "gain"):
        raise ValueError("unknown candidate utility mode")
    if batch.episode_id != snapshot.episode_id or batch.map_revision != snapshot.revision:
        raise ValueError('candidate snapshot identity mismatch')
    ranked = []
    for index, pose in enumerate(batch.slots):
        if pose is None:
            continue
        if math.dist(position, pose.position_m) < .25 and yaw_error(yaw, pose.yaw_rad) < .25:
            continue
        if any(now-item['time_s'] < cooldown_s and
               math.dist(pose.position_m, item['position_m']) < .6 and
               yaw_error(pose.yaw_rad, item['yaw_rad']) < .4 for item in history):
            continue
        if view_memory is not None:
            from .active_observation import first_unknown_cells
            hits = first_unknown_cells(snapshot, pose, camera, stride=64)
            gain = len(hits)
            effective_gain = sum(view_memory.weights(snapshot, pose, hits).values())
        else:
            gain = estimated_unknown_hits(snapshot, pose, camera)
            effective_gain = float(gain)
        # A distant frontier gateway need not itself expose new surface yet.
        utility = effective_gain if pose.source == 'frontier_view' else max(effective_gain, 1)
        if utility <= 0:
            continue
        duration_proxy = 1 + max(pose.path_length_m/limits.cruise,
                                 yaw_error(yaw, pose.yaw_rad)/limits.yaw_rate)
        ranked.append(dict(index=index, candidate_id=pose.candidate_id,
                           estimated_unknown_hits=gain, memory_weighted_unknown_hits=effective_gain,
                           observation_memory_discount=(effective_gain/gain if gain else 1.),
                           duration_proxy_s=duration_proxy,
                           score=utility if utility_mode=='gain' else utility/duration_proxy))
    return sorted(ranked, key=lambda x: (-x['score'],
        x['duration_proxy_s'] if utility_mode=='gain' else 0., x['candidate_id']))



def make_active_scan_poses(snapshot, center, heading, half_span, heights, lateral_offsets):
    """Finite diagnostic maneuvers, not a learned exploration policy.

    The fixed camera is NEVER rotated relative to the body. Forward/backward
    translation at two heights changes the actual body pitch during flight.
    Every target is routed and independently certified against observed space.
    """
    if (not all(math.isfinite(v) for v in (*center, heading, half_span, *heights, *lateral_offsets))
            or half_span <= 0 or len(heights) != 2 or heights[0] >= heights[1]):
        raise ValueError('invalid active scan geometry')
    forward = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-math.sin(heading), math.cos(heading)])
    poses = []
    for lateral in lateral_offsets:
        for along,z in ((-half_span,heights[0]),(half_span,heights[0]),
                        (half_span,heights[1]),(-half_span,heights[1])):
            xy = np.asarray(center[:2]) + along*forward + lateral*side
            point = (float(xy[0]),float(xy[1]),float(z))
            idx = snapshot.spec.index(point)
            if not snapshot.spec.contains(idx) or snapshot.state[idx] != 0:
                raise ValueError('active scan target outside observed free space')
            poses.append(ObservationPose(f'scan_{len(poses)}',point,heading,0.,'active_sweep',idx))
    return poses



def make_explicit_scan_poses(snapshot, targets):
    """Fixed diagnostic requests; every actual route still needs certification.

    These are not policy actions or a rule fallback. Known-free membership here
    alone does not establish clearance; the normal planner validates each move.
    """
    if not isinstance(targets, list) or not targets:
        raise ValueError('explicit scan requires a nonempty target list')
    poses = []
    for target in targets:
        point = tuple(float(x) for x in target['position_m'])
        yaw = float(target['yaw_rad'])
        if len(point) != 3 or not all(math.isfinite(x) for x in (*point, yaw)):
            raise ValueError('invalid explicit observation pose')
        index = snapshot.spec.index(point)
        if not snapshot.spec.contains(index) or snapshot.state[index] != 0:
            raise ValueError('explicit scan target outside observed free space')
        poses.append(ObservationPose(f'explicit_scan_{len(poses)}',point,yaw,0.,'active_sweep',index))
    return poses


def run_continuous_mission(probe, cfg, task, mapper, capture, report, limits, *, diagnostic_hook=None):
    """Native finite-horizon test. Budget exhaustion never means map completion."""
    options = task['mission']
    pc, execution = task['planning'], task['execution']
    margin = pc['tracking_margin_m']
    clearance_mode = pc.get('clearance_mode','cube')
    report['route_clearance_mode'] = clearance_mode
    clearance = limits.obstacle_center_distance + margin
    bounds = (cfg['scene']['flight_bounds_min_m'], cfg['scene']['flight_bounds_max_m'])
    profile = WallProfile()
    started = time.perf_counter()
    start_time = probe.timing.physics_time_s
    state = probe.telemetry()
    initial_position = np.array(state['position_m'])
    first_sensor_count = report['frames'][0]['fusion']['new_sensor_voxels']
    report.update(case='continuous', goals=[], decisions=[], planner_failures=[],
                  policy='observed_map_'+options.get('candidate_utility','gain_rate'), exploration_complete=False)
    history = []
    memory_cfg = options.get('observation_memory')
    from .observation_memory import ObservationMemory
    view_memory = ObservationMemory(mapper.snapshot(), **memory_cfg) if memory_cfg is not None else None
    report['observation_memory'] = dict(enabled=view_memory is not None, outcomes=[],
        affects='candidate utility only', map_mutation=False)
    if view_memory is not None:
        report['policy'] += '_with_view_outcome_memory'
    active_attempt = None
    active_sensor_novelty = 0
    scan_cfg = options.get('active_scan')
    if scan_cfg and 'poses' in scan_cfg:
        scan_poses = make_explicit_scan_poses(mapper.snapshot(), scan_cfg['poses'])
    else:
        scan_poses = (make_active_scan_poses(mapper.snapshot(), initial_position,
            scan_cfg['heading_rad'],scan_cfg['half_span_m'],scan_cfg['heights_m'],scan_cfg['lateral_offsets_m'])
            if scan_cfg else [])
    scan_index = 0
    observed_scan_count = 0
    observation_attempt=ObservationAttempt(execution.get('max_uninformative_observation_s',1.0))
    explored = 0
    report['active_scan'] = dict(enabled=bool(scan_poses),fixed_camera_unchanged=True,
        diagnostic_sequence=[asdict(p) for p in scan_poses],progress=[])
    active = trajectory = None
    mode, stop_reason = 'IDLE', 'TIME_BUDGET'
    abort_after_stop = None
    completed = 0
    reachable_high_water, last_graph_growth = 0, start_time
    adaptive_cfg = options.get('active_observation')
    report['active_observation'] = dict(enabled=bool(adaptive_cfg),trigger_count=0,
        policy='clearance_support_rule' if adaptive_cfg else None,preprogrammed_scan=bool(scan_poses))
    if adaptive_cfg:
        report['policy'] += '_with_clearance_recovery'
    goal_started = start_time
    certified_revision = mapper.revision
    decision_steps = round(probe.control_hz / pc['decision_hz'])
    sensor_steps = round(probe.control_hz / task['sensor']['fusion_hz'])
    if decision_steps < 1 or sensor_steps < 1 or any(not math.isclose(n*hz, probe.control_hz)
            for n, hz in ((decision_steps, pc['decision_hz']), (sensor_steps, task['sensor']['fusion_hz']))):
        raise ValueError('mission sampling frequencies require integer control ratios')

    def remember(pose, now):
        history.append(dict(position_m=pose.position_m, yaw_rad=pose.yaw_rad, time_s=now))

    def brake(reason, now):
        nonlocal trajectory, mode, active, abort_after_stop, certified_revision
        yaw_rate = state.get('substeps', [dict(yaw_rate_rps=0.)])[-1]['yaw_rate_rps']
        with profile.measure('brake_planning'):
            result, certificate = plan_braking_trajectory(mapper.snapshot(), state['position_m'],
                state['linear_velocity_mps'], state['yaw_rad'], yaw_rate, now, limits,
                tracking_margin=margin, trajectory_id=f'brake_{len(report["events"])}',
                acceleration_fraction=pc['reference_acceleration_fraction'],flight_bounds=bounds)
        report['events'].append(dict(event='BRAKE_REQUEST', time_s=now, reason=reason,
                                     certificate=certificate))
        if active is not None:
            remember(active, now)
        observation_attempt.reset()
        active = None
        if result is None:
            return False
        trajectory, mode = result, 'BRAKING'
        certified_revision = mapper.revision
        report['plans'].append(dict(kind='BRAKE',reason=reason,certificate=certificate,trajectory=result.to_dict()))
        if reason == 'NO_VALID_CANDIDATE':
            abort_after_stop = reason
        return True

    for step in range(round(options['max_sim_time_s']*probe.control_hz)):
        now = probe.timing.physics_time_s
        if diagnostic_hook is not None:
            diagnostic_hook(now,state,trajectory,mode,report)
        # A new map may invalidate a moving reference between 1 Hz decisions.
        # Recheck before issuing any further physical control step.
        if trajectory is not None and (mapper.revision != certified_revision or step % decision_steps == 0):
            with profile.measure('trajectory_revalidation'):
                geometry = ObservedMapGeometry(mapper.snapshot())
                certificate = (certify_trajectory(trajectory, geometry, limits, tracking_margin=margin,
                    from_time_s=now,flight_bounds=bounds) if now < trajectory.end_time else
                    dict(passed=geometry.clearance(trajectory.sample(now).position, clearance+.01)>=clearance and
                         within_flight_bounds(trajectory.sample(now).position,bounds),
                         reason='HOLD_CLEARANCE'))
            certified_revision = mapper.revision
            if not certificate['passed']:
                report['events'].append(dict(event='REFERENCE_INVALIDATED',time_s=now,mode=mode,
                    trajectory_id=trajectory.trajectory_id,map_revision=mapper.revision,certificate=certificate))
                if not brake('MAP_INVALIDATED', now):
                    stop_reason = 'NO_SAFE_BRAKE'
                    break
        if mode == 'BRAKING' and now >= trajectory.end_time and state['speed_mps'] <= .1:
            report['events'].append(dict(event='SAFE_STOP', time_s=now,speed_mps=state['speed_mps']))
            if diagnostic_hook is not None and diagnostic_hook.stop_after_safe_stop:
                stop_reason = 'DIAGNOSTIC_SAFE_STOP'
                break
            mode = 'IDLE'
            if abort_after_stop:
                stop_reason = abort_after_stop
                break
        if step % decision_steps == 0:
            if active is None and mode != 'BRAKING':
                decision_started = time.perf_counter()
                snapshot = mapper.snapshot()
                with profile.measure('route_clearance_mask'):
                    safe = clearance_mask(snapshot, clearance, bounds, mode=clearance_mode)
                reachable,_ = _reachable(snapshot,safe,state['position_m'])
                if len(reachable)>reachable_high_water:
                    reachable_high_water,last_graph_growth=len(reachable),now
                support_features={}
                support_audit=dict(triggered=False,stagnation_s=now-last_graph_growth)
                if scan_index < len(scan_poses):
                    # Explicit observation maneuver probe: only this diagnostic
                    # overrides normal candidate selection. PPO is not connected.
                    batch = CandidateBatch(f'{snapshot.episode_id}:scan:{scan_index}:{snapshot.revision}',
                        snapshot.episode_id,snapshot.revision,
                        (scan_poses[scan_index],)+(None,)*(pc['slots']-1),False)
                    ranked = [dict(index=0,candidate_id=scan_poses[scan_index].candidate_id,
                                   estimated_unknown_hits=0,score=0.)]
                else:
                    with profile.measure('candidate_generation'):
                        batch = generate_candidates(snapshot, state['position_m'],
                            batch_sequence=len(report['decisions']), slots=pc['slots'],
                            clearance_m=clearance, bounds=bounds, local_route_m=pc['local_route_m'],
                            standoff_m=pc['frontier_standoff_m'], camera=cfg['camera'],clearance_mode=clearance_mode)
                    if adaptive_cfg and now-last_graph_growth>=adaptive_cfg['stagnation_s']:
                        from .active_observation import augment_clearance_views
                        with profile.measure('clearance_observation_candidates'):
                            batch,support_features,audit = augment_clearance_views(snapshot,batch,
                                state['position_m'],cfg['camera'],safe,clearance,history,now,
                                cooldown_s=options['goal_cooldown_s'],max_views=adaptive_cfg['max_views'],
                                max_positions=adaptive_cfg['max_positions'],local_route_m=pc['local_route_m'],
                                bounds=bounds,subvoxel_offset_fraction=adaptive_cfg.get('subvoxel_offset_fraction',0.),
                                view_memory=view_memory,clearance_mode=clearance_mode,
                                selection=adaptive_cfg.get('selection','weighted_coverage_v1'))
                        support_audit.update(audit,triggered=True)
                        report['active_observation']['trigger_count'] += 1
                        print(f'MISSION_CLEARANCE_VIEWS={audit}',flush=True)
                    with profile.measure('candidate_ranking'):
                        ranked = rank_candidates(snapshot, batch, state['position_m'], state['yaw_rad'],
                            cfg['camera'], history, now, limits, options['goal_cooldown_s'],
                            utility_mode=options.get('candidate_utility','gain_rate'),view_memory=view_memory)
                    if support_features:
                        for entry in ranked:
                            entry.update(support_features.get(entry['candidate_id'],{}))
                        ranked.sort(key=lambda e:(-e.get('clearance_support_score',0.),-e['score'],
                                                  e['duration_proxy_s'],e['candidate_id']))
                decision = dict(time_s=now, batch=asdict(batch), ranked=ranked, selected_index=None,
                                active_observation=support_audit)
                report['decisions'].append(decision)
                decision['reachable_safe_voxels'] = len(reachable)
                decision['reachable_outside_prior'] = sum(not snapshot.trusted_launch[i] for i in reachable)
                for entry in ranked[:options['max_plan_attempts']]:
                    pose = batch.resolve(entry['index'], batch.batch_id)
                    with profile.measure('astar'):
                        route = astar(snapshot, state['position_m'], pose.position_m,
                                      clearance, bounds, safe=safe)
                    with profile.measure('trajectory_planning'):
                        result, certificate = plan_bspline(snapshot, route, limits,
                            start_yaw=state['yaw_rad'], goal_yaw=pose.yaw_rad, start_time=now,
                            velocity=state['linear_velocity_mps'], tracking_margin=margin,
                            trajectory_id=f'goal_{len(report["goals"])}',
                            acceleration_fraction=pc['reference_acceleration_fraction'],flight_bounds=bounds)
                    plan = dict(kind='GOAL', candidate_id=pose.candidate_id, route=asdict(route),
                                certificate=certificate, trajectory=result.to_dict() if result else None)
                    report['plans'].append(plan)
                    if result is None:
                        report['planner_failures'].append(dict(time_s=now, candidate_id=pose.candidate_id,
                                                             reason=certificate['reason']))
                        continue
                    active, trajectory, mode = pose, result, 'EXECUTING'
                    certified_revision = mapper.revision
                    goal_started = now
                    observation_attempt.reset()
                    active_sensor_novelty = 0
                    if view_memory is not None:
                        from .active_observation import first_unknown_cells
                        predicted = (first_unknown_cells(snapshot, pose, cfg['camera'], stride=64) |
                                     first_unknown_cells(snapshot, pose, cfg['camera'], stride=80))
                        active_attempt = view_memory.begin(snapshot, pose, predicted)
                    decision['selected_index'] = entry['index']
                    report['goals'].append(dict(pose=asdict(pose), batch_id=batch.batch_id,
                        start_time_s=now, initial_position_m=state['position_m'], completed=False,
                        reachable_before=len(reachable),
                        trajectory_id=trajectory.trajectory_id, estimated_unknown_hits=entry['estimated_unknown_hits']))
                    if 'goal_request' not in report:
                        report.update(goal_request=dict(pose=asdict(pose), candidate_batch_id=batch.batch_id),
                                      route=asdict(route))
                    print(f'MISSION_GOAL={len(report["goals"])} position={pose.position_m} yaw={pose.yaw_rad:.3f}', flush=True)
                    break
                decision['decision_wall_s'] = time.perf_counter()-decision_started
                if active is None:
                    if not brake('NO_VALID_CANDIDATE', now):
                        stop_reason = 'NO_SAFE_BRAKE'
                        break
            elif mode == 'EXECUTING' and now-goal_started > options['goal_timeout_s']:
                if not brake('GOAL_TIMEOUT', now):
                    stop_reason = 'NO_SAFE_BRAKE'
                    break
        with profile.measure('physics_control_step'):
            state = probe.step_trajectory(trajectory, limits)
        row = dict(state, step=step+1, time_s=probe.timing.physics_time_s, mode=mode,
                   map_revision=mapper.revision, observation_completed=False,
                   trajectory_id=trajectory.trajectory_id if trajectory is not None else None,
                   goal_index=len(report['goals'])-1,
                   goal_position_m=list(active.position_m) if active else None,
                   goal_yaw_rad=active.yaw_rad if active else None)
        report['trace'].append(row)
        if not state['finite'] or state['collision'] or state['out_of_bounds']:
            stop_reason = 'PHYSICAL_SAFETY_EVENT'
            break
        if max(sub['tracking_error_m'] for sub in state['substeps']) > margin:
            stop_reason = 'TRACKING_MARGIN_EXCEEDED'
            break
        if (step+1) % sensor_steps == 0:
            with profile.measure('depth_render_and_fusion'):
                fusion = capture()
            if active is not None:
                active_sensor_novelty += fusion.new_sensor_voxels
            row['fusion'] = asdict(fusion)
            reached = (active is not None and mode == 'EXECUTING' and
                probe.timing.physics_time_s >= trajectory.end_time and
                math.dist(state['position_m'], active.position_m) <= execution['goal_position_tolerance_m'] and
                yaw_error(state['yaw_rad'], active.yaw_rad) <= execution['goal_yaw_tolerance_rad'] and
                state['speed_mps'] <= execution['max_arrival_speed_mps'] and state['up_z'] >= math.cos(.2))
            outcome=observation_attempt.update(reached,fusion,probe.timing.physics_time_s)
            if outcome is not None:
                observed=outcome=='OBSERVED'
                goal = report['goals'][-1]
                goal.update(completed=observed, status=outcome, observation_attempt_finished=True,
                    end_time_s=probe.timing.physics_time_s,
                    position_error_m=math.dist(state['position_m'], active.position_m),
                    yaw_error_rad=yaw_error(state['yaw_rad'], active.yaw_rad))
                snap_after=mapper.snapshot()
                reach_after,_=_reachable(snap_after,clearance_mask(snap_after,clearance,bounds,mode=clearance_mode),state['position_m'])
                goal.update(reachable_after=len(reach_after),
                    reachable_outside_prior_after=sum(not snap_after.trusted_launch[i] for i in reach_after),
                    valid_rays_at_completion=fusion.valid_rays)
                goal['measured_new_sensor_voxels_during_execution'] = active_sensor_novelty
                if view_memory is not None:
                    memory_outcome = view_memory.finish(active_attempt, snap_after, probe.timing.physics_time_s,
                                                        active_sensor_novelty)
                    goal['view_outcome'] = memory_outcome
                    report['observation_memory']['outcomes'].append(memory_outcome)
                    active_attempt = None
                row['observation_completed'] = observed
                row['observation_attempt_outcome'] = outcome
                remember(active, probe.timing.physics_time_s)
                completed += int(observed)
                if active.source == 'active_sweep':
                    scan_index += 1
                    observed_scan_count += int(observed)
                    snap = mapper.snapshot()
                    reachable,_ = _reachable(snap,clearance_mask(snap,clearance,bounds,mode=clearance_mode),state['position_m'])
                    report['active_scan']['progress'].append(dict(time_s=probe.timing.physics_time_s,
                        finished_scan_attempts=scan_index, completed_scan_goals=observed_scan_count,
                        outcome=outcome,reachable_safe_voxels=len(reachable),
                        reachable_outside_prior=sum(not snap.trusted_launch[i] for i in reachable)))
                else:
                    explored += int(observed)
                active, mode = None, 'IDLE'
                report['events'].append(dict(event='GOAL_OBSERVED' if observed else 'UNINFORMATIVE_VIEW',
                                             outcome=outcome,time_s=probe.timing.physics_time_s,
                                             goal_index=len(report['goals'])-1))
                print(f'MISSION_OBSERVATION_OUTCOME={outcome} observed={completed} sim_time={probe.timing.physics_time_s:.2f}', flush=True)
                if explored >= options['goal_budget']:
                    stop_reason = 'GOAL_BUDGET'
                    break
        if (step+1) % round(probe.control_hz*5) == 0:
            print(f'MISSION_PROGRESS time={probe.timing.physics_time_s:.1f} completed={completed} '
                  f'position={state["position_m"]} mode={mode}', flush=True)

    # Scene truth is used ONLY here, after execution, for independent evaluation.
    physical = [s for row in report['trace'] for s in row['substeps']]
    if not physical:
        report.update(passed=False, stop_reason=stop_reason, profile=profile.report())
        return
    positions = np.array([initial_position, *[s['position_m'] for s in physical]])
    velocities = np.array([s['velocity_mps'] for s in physical])
    gaps = positions[:, 2]-limits.radius
    for obstacle in cfg['scene']['obstacles']:
        delta = np.maximum(np.abs(positions-obstacle['position_m'])-np.array(obstacle['size_m'])/2, 0.)
        gaps = np.minimum(gaps, np.linalg.norm(delta, axis=1)-limits.radius)
    lower, upper = np.array(task['map']['surveyed_launch_min_m']), np.array(task['map']['surveyed_launch_max_m'])
    outside = np.any((positions < lower) | (positions > upper), axis=1)
    # The initial sample has zero duration; count actual physics intervals only.
    outside_steps = outside[1:]
    longest = streak = 0
    for value in outside_steps:
        streak = streak+1 if value else 0
        longest = max(longest,streak)
    visited_outside = {mapper.spec.index(p) for p,flag in zip(positions[1:],outside_steps) if flag}
    elapsed = probe.timing.physics_time_s-start_time
    wall = time.perf_counter()-started
    novelty = sum(f['fusion']['new_sensor_voxels'] for f in report['frames'])-first_sensor_count
    metrics = dict(completed_goals=completed,completed_exploration_goals=explored,
        completed_scan_goals=observed_scan_count,finished_scan_attempts=scan_index,
        uninformative_views=sum(g.get('status') in ('NO_VALID_DEPTH','NO_MAP_UPDATE') for g in report['goals']),
        attempted_goals=len(report['goals']),
        new_sensor_voxels_after_first=novelty, sim_duration_s=elapsed, loop_wall_time_s=wall,
        simulated_seconds_per_wall_second=elapsed/wall, path_length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),
        max_distance_from_start_m=float(np.linalg.norm(positions-initial_position,axis=1).max()),
        decision_latency_p95_s=float(np.quantile([d['decision_wall_s'] for d in report['decisions']],.95)),
        exited_surveyed_launch=bool(outside_steps.any()), outside_launch_substep_fraction=float(outside_steps.mean()),
        outside_launch_duration_s=float(outside_steps.sum()*probe.physics_dt),
        longest_outside_launch_interval_s=float(longest*probe.physics_dt),
        unique_visited_voxels_outside_launch=len(visited_outside),
        min_actual_surface_gap_lower_bound_m=float(gaps.min()),
        max_actual_speed_mps=float(np.linalg.norm(velocities,axis=1).max()),
        max_actual_ascent_mps=float(max(0.,velocities[:,2].max())),
        max_actual_descent_mps=float(max(0.,-velocities[:,2].min())),
        max_actual_acceleration_mps2=max(s['acceleration_mps2'] for s in physical),
        max_actual_yaw_rate_rps=max(abs(s['yaw_rate_rps']) for s in physical),
        max_tracking_error_m=max(s['tracking_error_m'] for s in physical),
        stopped_control_fraction=float(np.mean([r['speed_mps']<.1 for r in report['trace']])))
    checks = dict(min_completed_goals=explored>=options['min_completed_goals'],
        active_scan_completed=observed_scan_count==len(scan_poses),
        active_scan_sequence_finished=scan_index==len(scan_poses),
        new_information=novelty>=options['min_new_sensor_voxels'],
        required_launch_exit=(not options.get('require_exit_launch',False) or bool(outside.any())),
        sustained_launch_exit=metrics['longest_outside_launch_interval_s']>=options.get('min_continuous_outside_s',0.),
        spatial_progress=metrics['max_distance_from_start_m']>=options.get('min_max_excursion_m',0.),
        actual_translation=metrics['path_length_m']>=options['min_path_length_m'],
        no_safety_abort=stop_reason not in ('NO_SAFE_BRAKE','PHYSICAL_SAFETY_EVENT','TRACKING_MARGIN_EXCEEDED'),
        obstacle_gap=gaps.min()>=limits.obstacle_gap,
        actual_speed=metrics['max_actual_speed_mps']<=limits.speed,
        actual_vertical_speed=metrics['max_actual_ascent_mps']<=limits.ascent and metrics['max_actual_descent_mps']<=limits.descent,
        actual_acceleration=metrics['max_actual_acceleration_mps2']<=limits.acceleration,
        actual_yaw_rate=metrics['max_actual_yaw_rate_rps']<=limits.yaw_rate,
        tracking_within_margin=metrics['max_tracking_error_m']<=margin,
        timing=probe.timing.report()['valid'])
    report['checks'].update({k:bool(v) for k,v in checks.items()})
    report.update(metrics=metrics, profile=profile.report(), stop_reason=stop_reason,
                  physics_timing=probe.timing.report(), passed=all(report['checks'].values()))
