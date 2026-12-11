#!/usr/bin/env python3
"""Summarize audited full training episodes; keep partial tails out of means."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows, sources, tails = [], {}, []
    contract, prior_end = None, None
    def read(path):
        raw = path.read_bytes(); sources[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for run in args.runs:
        summary = read(run / 'summary.json')
        audit = read(run / 'parallel_audit.json')
        assert summary['passed'] and audit['passed'] and audit['sensor_audits_included'] and not audit['partial']
        current = json.loads(json.dumps({k: summary[k] for k in ('task_config', 'config', 'settings')}))
        current['task_config']['candidate_ppo'].pop('total_steps', None)
        current['settings'].pop('total_steps', None)
        if contract is None: contract = current
        assert current == contract
        initial = summary['initial_train_steps']
        assert prior_end is None or initial == prior_end
        prior_end = summary['cumulative_train_steps']
        workers = summary['collection']['workers']
        expected = summary['settings']['episode_steps']
        boundary = current['task_config']['map']['surveyed_launch_max_m'][0]
        for worker in range(workers):
            directory = run / f'worker_{worker}'
            native = read(directory / 'report.json')
            progress = read(directory / 'curriculum_progress_audit.json')
            assert native['passed'] and all(native['checks'].values()) and progress['passed']
            for name in ['depth_evidence_audit.json', 'measured_reward_audit.json', 'execution_feedback_audit.json']:
                assert read(directory / name)['passed']
            steps, trace, goals = defaultdict(list), defaultdict(list), defaultdict(list)
            for t in native['transitions']: steps[t['episode_id']].append(t)
            for t in native['trace']: trace[t['episode_id']].append(t)
            for g in progress['new_cell_goals']: goals[g['episode_id']].append(g)
            audited = {e['episode_id']: e for e in progress['episodes']}
            cursor = 0
            for episode in native['episodes']:
                ep = episode['episode_id']; ts = steps[ep]; cursor += len(ts)
                assert len(ts) == episode['decisions']
                if len(ts) != expected or not ts[-1]['truncated'] or any(t['terminated'] for t in ts):
                    tails.append(dict(segment=str(run), worker=worker, episode_id=ep, steps=len(ts)))
                    continue
                a = audited[ep]
                total = sum(t['reward'] for t in ts)
                assert math.isclose(total, episode['return_sum'], abs_tol=1e-8)
                parts = defaultdict(float)
                for t in ts:
                    assert math.isclose(sum(t['reward_components'].values()), t['reward'], abs_tol=1e-9)
                    for key, value in t['reward_components'].items(): parts[key] += value
                arrivals = [event for t in ts for event in t['measured_progress_reward']['arrival_events']]
                credited = sum(e['credited'] for e in arrivals)
                assert credited <= current['task_config']['exploration_reward']['max_arrivals_per_episode']
                assert math.isclose(parts['candidate_arrival'], credited * current['task_config']['exploration_reward']['arrival_bonus'], abs_tol=1e-8)
                positions = {round(t['time_s'], 6): t['position_m'] for t in trace[ep]}
                far_cells = set(); far_observations = 0
                for goal in goals[ep]:
                    if not goal['verified_new_cell_goal_completed']: continue
                    pos = positions[round(goal['end_time_s'], 6)]
                    if pos[0] >= boundary + .5:
                        far_observations += 1; far_cells.add(tuple(goal['target_cell']))
                substeps = [s for t in trace[ep] for s in t['substeps']]
                maximum = max(s['position_m'][0] for s in substeps)
                start = None; longest = 0.
                for s in substeps:
                    if s['position_m'][0] > boundary:
                        if start is None: start = s['time_s']
                        longest = max(longest, s['time_s'] - start)
                    else: start = None
                rows.append(dict(segment=str(run.resolve()), worker=worker, episode_id=ep,
                    cumulative_steps=initial + cursor * workers, steps=len(ts), episode_return=total,
                    new_voxels=a['new_sensor_voxels'], new_safe_cells=a['first_certified_connected_cells'],
                    observed_new_cells=a['unique_new_cells_at_completed_goals'],
                    far_observed_new_cells=len(far_cells), far_verified_observations=far_observations,
                    maximum_actual_x_m=maximum, longest_east_outside_s=longest,
                    reached_half_m_beyond_launch=maximum >= boundary + .5,
                    credited_arrivals=credited, repeated_cell_arrivals=sum(e['reason']=='REPEATED_CELL' for e in arrivals),
                    info_reward=parts['assigned_information'] + parts['shared_information'],
                    connected_reward=parts['connected_progress'], arrival_reward=parts['candidate_arrival'],
                    task_potential_reward=parts['task_potential'], unshaped_return=total-parts['task_potential'],
                    time_reward=parts['time'], travel_reward=parts['travel'],
                    other_reward=sum(v for k,v in parts.items() if k not in ('assigned_information','shared_information','connected_progress','candidate_arrival','task_potential','time','travel'))))
    groups = []
    for step in sorted({r['cumulative_steps'] for r in rows}):
        group = [r for r in rows if r['cumulative_steps']==step]
        mean = lambda key: sum(r[key] for r in group) / len(group)
        groups.append(dict(cumulative_steps=step, episodes=len(group),
            episodes_reaching_half_m_beyond_launch=sum(r['reached_half_m_beyond_launch'] for r in group),
            episodes_with_far_new_cell_observation=sum(r['far_observed_new_cells'] > 0 for r in group),
            **{'mean_'+key: mean(key) for key in ('episode_return','new_voxels','new_safe_cells','observed_new_cells',
                 'far_observed_new_cells','credited_arrivals','repeated_cell_arrivals','info_reward','connected_reward',
                 'arrival_reward','task_potential_reward','unshaped_return','time_reward','travel_reward','other_reward')}))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('episodes.csv', rows), ('groups.csv', groups)]:
        with (args.output/name).open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    result=dict(cumulative_steps=prior_end, full_episodes=len(rows), excluded_tails=tails, groups=groups,
        source_hashes=sources, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Audited full training episodes only, not independent fixed-policy evaluations. '
              'Far observations require audited new-cell completion and actual endpoint x at least 0.5 m beyond launch. '
              'Credit is deduplicated by target cell per episode; repeated arrivals do not earn new arrival bonuses.')
    (args.output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','excluded_tails')}, indent=2))


if __name__ == '__main__': main()
