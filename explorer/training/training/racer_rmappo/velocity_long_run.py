"""Accounting, learning-rate and single-mission rules for long training."""
from __future__ import annotations

import math
from statistics import mean


def long_run_learning_rate(ppo, update_index):
    schedule = ppo['long_run_schedule']
    elapsed = max(0, int(update_index) - int(schedule['origin_update']))
    warmup, total = int(schedule['warmup_updates']), int(schedule['total_updates'])
    start, peak, floor = (float(schedule[key]) for key in ('start_lr', 'peak_lr', 'minimum_lr'))
    if not (0 < warmup < total and 0 < floor <= start <= peak):
        raise ValueError('invalid long-run learning-rate schedule')
    if elapsed < warmup:
        return start + (peak - start) * elapsed / warmup
    progress = min(1., (elapsed - warmup) / (total - warmup))
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def single_mission_result(*, coverage, home_coverage, collision, out_of_bounds,
                          timeout, steps, policy_hz, target=.9, milestone_times=None, completed=None):
    """A crash always fails, including a crash on the target-coverage step."""
    if not 0 < target <= 1 or not 0 <= coverage <= 1 or steps < 1:
        raise ValueError('invalid mission coverage/target/length')
    success = coverage >= target and not collision and not out_of_bounds
    if completed is not None:
        success = success and bool(completed)
    reason = ('collision' if collision else 'out_of_bounds' if out_of_bounds else
              'completed' if success else 'timeout' if timeout else 'evaluation_deadline')
    elapsed = steps / policy_hz
    milestones = milestone_times or {}
    return dict(success=success, reason=reason, target_coverage=target,
                final_whole_map_coverage=coverage, final_home_coverage=list(home_coverage),
                weakest_home_coverage=min(home_coverage), collision=bool(collision),
                out_of_bounds=bool(out_of_bounds), steps=int(steps), duration_s=elapsed,
                time_to_target_s=(milestones.get(target) or elapsed) if success else None,
                time_to_90_s=(milestones.get(.9) if milestones.get(.9) is not None else
                              elapsed if success and math.isclose(target,.9) else None),
                time_to_95_s=(milestones.get(.95) if milestones.get(.95) is not None else
                              elapsed if success and math.isclose(target,.95) else None),
                time_to_100_s=milestones.get(1.0))


def record_coverage_milestones(times, coverage, elapsed_s, *, healthy=True):
    """90% is telemetry, not a terminal event when the mission target is 95%."""
    if healthy:
        for threshold in times:
            if times[threshold] is None and coverage >= threshold:
                times[threshold] = float(elapsed_s)


def checkpoint_rank(row):
    """A collision-free checkpoint outranks a crash-prone high-coverage one."""
    return (row['collision_free_rate'], row['success_rate'],
            row['final_coverage_mean'], row['final_coverage_min'])


def initialize_fresh_checkpoint(config, path, flight_contract):
    """Create seeded random networks and empty Adam state on CPU, at u0."""
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace
    from .velocity_ppo import VelocityMAPPOTrainer
    path = Path(path)
    if path.exists():
        raise FileExistsError('refuse to overwrite a fresh initialization receipt')
    cfg = deepcopy(config)
    cfg['training'].update(device='cpu', output_dir=str(path.parent))
    trainer = VelocityMAPPOTrainer(cfg, SimpleNamespace(flight_model_contract=flight_contract))
    return trainer.save(path.name)


def aggregate_single_missions(reports, *, expected_target=.9):
    if not reports or any(not r.get('passed') or r.get('worlds') != 1 or
                          not r.get('single_mission') or not r.get('deterministic') for r in reports):
        raise ValueError('expected completed deterministic single-world single-mission reports')
    if len({r['checkpoint_update'] for r in reports}) != 1:
        raise ValueError('evaluation checkpoints differ')
    metrics = {r.get('coverage_metric', 'horizontal_columns_v1') for r in reports}
    if len(metrics) != 1:
        raise ValueError('cannot aggregate horizontal and volume coverage as the same metric')
    if any(not math.isclose(r['mission']['target_coverage'], expected_target) for r in reports):
        raise ValueError(f'formal success requires {expected_target:.0%} coverage; cannot mix mission targets')
    missions = [r['mission'] for r in reports]
    times = [m.get('time_to_target_s', m.get('time_to_90_s') if math.isclose(expected_target,.9) else None)
             for m in missions if m['success']]
    times = [t for t in times if t is not None]
    at_90 = [m['time_to_90_s'] for m in missions if m.get('time_to_90_s') is not None]
    at_95 = [m['time_to_95_s'] for m in missions if m.get('time_to_95_s') is not None]
    result = dict(
        coverage_metric=metrics.pop(),
        evaluation_maps=len(reports), success_rate=mean(m['success'] for m in missions),
        collision_free_rate=mean(not m['collision'] and not m['out_of_bounds'] for m in missions),
        final_coverage_mean=mean(m['final_whole_map_coverage'] for m in missions),
        final_coverage_min=min(m['final_whole_map_coverage'] for m in missions),
        weakest_region_coverage_mean=mean(m['weakest_home_coverage'] for m in missions),
        static_collision_missions=sum(r['metrics']['obstacle_collision_episodes'] > 0 for r in reports),
        peer_collision_missions=sum(r['metrics']['peer_collision_episodes'] > 0 for r in reports),
        collision_missions=sum(m['collision'] for m in missions),
        out_of_bounds_missions=sum(m['out_of_bounds'] for m in missions),
        timeout_missions=sum(m['reason'] == 'timeout' for m in missions),
        duration_mean_s=mean(m['duration_s'] for m in missions),
        time_to_target_mean_s=mean(times) if times else None,
        time_to_90_mean_s=mean(at_90) if at_90 else None,
        time_to_95_mean_s=mean(at_95) if at_95 else None,
        missions_reaching_90=len(at_90), missions_reaching_95=len(at_95),
        full_coverage_missions=sum(m['success'] and m['final_whole_map_coverage'] >= 1. for m in missions),
        mean_body_vx_mps=mean(r['metrics']['mean_body_vx_mps'] for r in reports),
        information_gain_mean=mean(r['metrics']['information_gain'] for r in reports),
        reward_mean=mean(r['metrics']['reward'] for r in reports),
        geofence_blocked_fraction=mean(r['metrics']['geofence_blocked_fraction'] for r in reports),
        minimum_peer_predicted_clearance_m=min(r['metrics']['minimum_rvo_peer_clearance_m'] for r in reports),
    )
    if result['coverage_metric'] == 'explorable_free_volume_v1':
        finals = [r['coverage_diagnostics']['final_measurement'] for r in reports]
        result.update(horizontal_final_coverage_mean=mean(s['horizontal_whole_map_coverage'][0] for s in finals),
                      false_free_fraction_mean=mean(s['false_free_fraction'][0] for s in finals),
                      observed_free_volume_m3_mean=mean(s['observed_free_volume_m3'][0] for s in finals),
                      explorable_volume_m3_mean=mean(s['explorable_volume_m3'][0] for s in finals))
        at_600 = []
        for report in reports:
            samples = report['coverage_diagnostics']['samples']
            prefix = [s for s in samples if s['time_s'] <= 600.]
            at_600.append(prefix[-1]['whole_map_coverage'][0])
        result['coverage_at_600s_or_earlier_terminal_mean'] = mean(at_600)
    return result


def segment_budget(origin_update, origin_transitions, added_updates, interval, worlds, agents, steps):
    if min(added_updates, interval, worlds, agents, steps) < 1:
        raise ValueError('positive update budget/interval/worlds/agents/steps required')
    batch = worlds * agents * steps
    return [dict(start=start, end=min(start + interval, added_updates),
                 updates=min(interval, added_updates - start),
                 global_update=origin_update + min(start + interval, added_updates),
                 agent_transitions=origin_transitions + min(start + interval, added_updates) * batch)
            for start in range(0, added_updates, interval)]
