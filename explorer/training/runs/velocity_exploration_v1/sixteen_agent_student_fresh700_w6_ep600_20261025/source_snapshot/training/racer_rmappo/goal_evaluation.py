"""Full episodes on a fixed held-out goal list, with independent GRU resets."""
from __future__ import annotations

import math
import torch

from .curriculum_goals import validate_goal_suite
from .rule_goals import FixedGoalProvider


@torch.no_grad()
def evaluate_goal_suite(trainer, suite, step_callback=None, *, action_seed=None):
    if action_seed is not None:
        if isinstance(action_seed, bool) or not isinstance(action_seed, int) or not 0 <= action_seed < 2**31:
            raise ValueError('action_seed must be an integer in [0, 2**31)')
        if trainer.policy_version != 'navigation_v2':
            raise ValueError('sampled suite requires navigation_v2')
    backend = trainer.backend
    if backend.num_envs != 1 or backend.num_agents != 1:
        raise ValueError('goal suite evaluation requires one drone and one environment')
    suite = validate_goal_suite(suite, backend.isaac_cfg)
    original_provider = backend.goal_provider
    original_diagnostics = backend.collect_diagnostics
    original_actor_training = trainer.actor.training
    backend.collect_diagnostics = True
    trainer.actor.eval()
    cases, total_steps = [], 0
    try:
        for case_index, case in enumerate(suite['cases']):
            backend.goal_provider = FixedGoalProvider(case['position_m'], case['yaw_rad'], goal_id=case['id'])
            observation, _ = backend.reset()
            hidden = trainer.actor.initial_hidden(1, 1, trainer.device)
            generator = None if action_seed is None else torch.Generator(device=trainer.device).manual_seed(action_seed + case_index)
            reward_sum = discounted_return = 0.0
            minimum_distance = math.inf
            reached_steps = yaw_failure_steps = tilt_failure_steps = 0
            component_sums = {}
            closest = None
            for step in range(backend.max_steps):
                if generator is None:
                    action, _, _, hidden = trainer.actor.step(observation, hidden, deterministic=True)
                else:
                    hidden = trainer.actor._next_hidden(observation, hidden)
                    distribution = trainer.actor._distribution(hidden)
                    noise = torch.randn(distribution.mean.shape, device=trainer.device, generator=generator)
                    action = torch.tanh(distribution.mean + distribution.stddev * noise)
                observation, _, reward, done, info = backend.step(action)
                row = info['diagnostic_snapshot']  # Terminal pose BEFORE backend auto-reset.
                if row['goal_id'] != case['id']:
                    raise RuntimeError('evaluation goal changed during an episode')
                if not math.isfinite(row['reward']):
                    raise RuntimeError('non-finite evaluation reward')
                if row['target_distance_m'] < minimum_distance:
                    minimum_distance = row['target_distance_m']
                    closest = {k: row[k] for k in ('episode_step','position_m','target_distance_m','target_yaw_error_rad','body_tilt_rad')}
                reached_steps += int(row['navigation_reached'])
                yaw_failure_steps += int(row['navigation_reached'] and abs(row['target_yaw_error_rad']) > backend.goal_yaw_rad)
                tilt_failure_steps += int(row['navigation_reached'] and row['body_tilt_rad'] > backend.goal_tilt_rad)
                reward_sum += row['reward']
                discounted_return += float(trainer.cfg['ppo']['gamma'])**step * row['reward']
                for key, value in row['reward_components'].items():
                    component_sums[key] = component_sums.get(key, 0.0) + value
                total_steps += 1
                if step_callback is not None:
                    step_callback(total_steps, info)
                if bool(done.item()):
                    break
            if not bool(done.item()):
                raise RuntimeError('goal suite episode failed to terminate at the configured horizon')
            record = dict(case, steps=step+1, seconds=(step+1)/backend.control_hz,
                          reward_sum=reward_sum, discounted_return=discounted_return,
                          minimum_target_distance_m=minimum_distance, closest=closest,
                          navigation_reached_steps=reached_steps, yaw_failure_when_near_steps=yaw_failure_steps,
                          tilt_failure_when_near_steps=tilt_failure_steps, reward_components_sum=component_sums,
                          final={k:row[k] for k in ('position_m','target_distance_m','target_yaw_error_rad','body_tilt_rad')},
                          **{k:row[k] for k in ('success','collision','out_of_bounds','stall','timeout')})
            record['timeout'] = bool(row['timeout'] and not row['success'])
            record['action_seed'] = None if action_seed is None else action_seed + case_index
            cases.append(record)
            print(f"[goal-suite] {case['id']} group={case['group']} success={row['success']} "
                  f"steps={step+1} min_distance={minimum_distance:.3f}", flush=True)
    finally:
        backend.goal_provider = original_provider
        backend.collect_diagnostics = original_diagnostics
        trainer.actor.train(original_actor_training)

    def summarize(rows):
        return {'episode_count':len(rows),
                **{key+'_episode_count':sum(int(r[key]) for r in rows) for key in ('success','collision','out_of_bounds','stall','timeout')},
                'success_episode_rate':sum(int(r['success']) for r in rows)/len(rows),
                'collision_free_success_rate':sum(int(r['success'] and not r['collision']) for r in rows)/len(rows),
                'out_of_bounds_episode_rate':sum(int(r['out_of_bounds']) for r in rows)/len(rows)}
    return dict(summarize(cases), steps=total_steps, cases=cases, goal_suite=suite,
                action_mode='deterministic' if action_seed is None else 'sampled', action_seed=action_seed,
                groups={group:summarize([c for c in cases if c['group']==group]) for group in sorted({c['group'] for c in cases})})
