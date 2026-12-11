#!/usr/bin/env python3
"""Independently reconstruct measured retry masks from causal execution logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def audit(directory):
    directory = Path(directory)
    report = json.loads((directory / 'report.json').read_text())
    config = report['task_config']['view_retry']
    logs = {o['batch_id']: o for o in report['feedback_observations']}
    decisions = {d['batch']['batch_id']: d for d in report['decisions']}
    checks = dict(declared_version=config['version'] in
        ('failed_view_cooldown_v1', 'repeated_zero_progress_cooldown_v2'),
        causal=True, context=True, base_mask=True, cooldown_mask=True,
        selected_action=True, blocked_log=True)
    masked_decisions = blocked_slots = saved_count = 0
    files = [directory / name for name in ('comparison_observations.npz', 'training_rollout.npz',
        'evaluation_rollout.npz', 'diagnostic_observations.npz') if (directory / name).exists()]
    checks['saved_observations'] = bool(files)
    for path in files:
        with np.load(path) as data:
            for i, batch_id in enumerate(data['batch_id']):
                saved_count += 1
                observation = logs[str(batch_id)]; decision = decisions[str(batch_id)]
                batch = decision['batch']; now = observation['time_s']
                all_records = [r for r in report['execution_feedback'] if r['episode_id'] == batch['episode_id']]
                count = observation['completed_feedback_records']; records = all_records[:count]
                checks['causal'] &= 0 <= count <= len(all_records)
                checks['causal'] &= all(r['time_s'] <= now + 1e-8 and r['map_revision'] <= batch['map_revision'] for r in records)
                checks['causal'] &= all(r['time_s'] >= now - 1e-8 for r in all_records[count:])
                active = observation['active']; ego = data['ego'][i]
                allow = (not bool(ego[7]) or (active is not None and
                    now - active['start_time_s'] >= report['task_config']['candidate_ppo']['min_goal_commit_s'])
                    or not bool(ego[27]))
                braking = bool(ego[16])
                before = np.asarray([p is not None and allow and not braking for p in batch['slots']]
                    + [bool(batch['continue_valid']) and not braking, True], dtype=bool)
                log = observation['view_retry']
                # The task phase and completion fraction are appended outside
                # OutcomeCandidateEnv after the retry mask is built from the
                # same monitor state. Reconstruct that state from the saved PPO
                # tensor, including the initialized fraction before frame one.
                if report['task_config'].get('task_completion') is not None:
                    arrived = bool(ego[-3]); fraction = float(ego[-2])
                elif report['task_config'].get('task_navigation') is not None:
                    arrived = bool(ego[-1]); fraction = 0.
                else:
                    arrived = False; fraction = 0.
                expected_context = dict(arrived_at_task=arrived,
                    task_completion_fraction=float(fraction))
                actual_context = log.get('context', {})
                checks['context'] &= (actual_context.get('arrived_at_task') == arrived
                    and math.isclose(actual_context.get('task_completion_fraction', -1.), fraction,
                                     rel_tol=0., abs_tol=5e-7))
                checks['base_mask'] &= np.array_equal(before, log['before_action_mask'])
                after = before.copy(); blocked = []
                for index, pose in enumerate(batch['slots']):
                    if pose is None or not before[index]:continue
                    matches = [(j, r) for j, r in enumerate(records)
                        if math.dist(r['position_m'], pose['position_m']) < config['position_radius_m']
                        and abs(math.remainder(r['yaw_rad'] - pose['yaw_rad'], 2*math.pi)) < config['yaw_radius_rad']]
                    if not matches:continue
                    j, r = max(matches, key=lambda pair: (pair[1]['time_s'], pair[0]))
                    failure = (r['outcome'] in ('NO_VALID_DEPTH', 'NO_MAP_UPDATE') and r['settled_frames'] >= 3
                        and now - r['time_s'] < config['cooldown_s']
                        and (r['outcome'] != 'NO_VALID_DEPTH' or r['settled_valid_rays'] == 0))
                    if failure:
                        after[index] = False
                        blocked.append(dict(index=index, candidate_id=pose['candidate_id'], record_index=j,
                            outcome=r['outcome'], retry_after_time_s=r['time_s'] + config['cooldown_s']))
                        continue
                    repeated = []
                    if (config['version'] == 'repeated_zero_progress_cooldown_v2' and arrived
                            and fraction < 1. and pose['source'] == 'task_view'
                            and float(data['candidates'][i, index, 17]) <= 0.):
                        recent = [pair for pair in matches
                            if 0 <= now - pair[1]['time_s'] < config.get('lookback_s', 30.)]
                        repeated = [pair for pair in recent if pair[1]['outcome'] == 'OBSERVED'
                            and pair[1]['settled_frames'] > 0 and pair[1]['new_sensor_voxels'] == 0
                            and pair[1]['newly_connected_cells'] == 0]
                    count = config.get('repeat_count', 2)
                    if len(repeated) >= count:
                        repeated = repeated[-count:]; after[index] = False
                        blocked.append(dict(index=index, candidate_id=pose['candidate_id'],
                            record_indices=[pair[0] for pair in repeated], outcome='REPEATED_ZERO_PROGRESS',
                            retry_after_time_s=repeated[-1][1]['time_s'] + config['cooldown_s']))
                masked_decisions += bool(blocked); blocked_slots += len(blocked)
                checks['blocked_log'] &= blocked == log['blocked']
                checks['cooldown_mask'] &= np.array_equal(after, data['action_mask'][i]) and np.array_equal(after, decision['action_mask'])
                checks['selected_action'] &= bool(after[int(data['action'][i])])
    checks = {k: bool(v) for k, v in checks.items()}
    result = dict(passed=all(checks.values()), checks=checks, saved_observations=saved_count,
        decisions_with_blocked_retries=masked_decisions, blocked_pose_slots=blocked_slots,
        scope='Measured failed/repeated-view availability only; not safety certification or exploration success.',
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest())
    (directory/'view_retry_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('directory', type=Path)
    result = audit(parser.parse_args().directory)
    print(json.dumps(result, indent=2)); raise SystemExit(0 if result['passed'] else 2)
