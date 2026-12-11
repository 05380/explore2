#!/usr/bin/env python3
"""Small native interface check, not a coverage or long-training experiment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT/'training', ROOT/'third_party/OmniDrones'):
    sys.path.insert(0, str(entry))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/exploration_student_viewpoint_two_agent.yaml')
    parser.add_argument('--mode', choices=('train', 'deployment'), required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-worlds', type=int, default=2)
    parser.add_argument('--full-rollout', action='store_true', help='benchmark one real configured PPO update')
    args = parser.parse_args()
    if args.mode == 'deployment' and args.checkpoint is None:
        parser.error('deployment probe requires the freshly checked student checkpoint')
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=False)
    import torch, yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config, resize_pinhole_intrinsics
    cfg = load_velocity_exploration_config(args.config)
    worlds, agents = args.num_worlds, int(cfg['scenario']['agents_per_world'])
    if worlds < 2:
        parser.error('independent-reset check requires at least two worlds')
    cfg['training']['output_dir'] = str(output/'model')
    if not args.full_rollout:
        cfg['ppo'].update(num_steps=64, recurrent_sequence_length=16, num_minibatches=2, update_epochs=1)
    cfg['training']['checkpoint_interval_updates'] = 1
    (output/'probe_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    isaac = yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[150., 150., 5.], flight_bounds_min_m=[-74.5, -74.5, .5],
        flight_bounds_max_m=[74.5, 74.5, 4.5], spawn_position_m=[0., 0., 1.5], obstacles=[])
    isaac['control'].update(control_hz=10., physics_steps_per_action=12, max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt'] = .1
    isaac['camera'].update(min_depth_m=.2, max_depth_m=10.)
    isaac['camera'] = resize_pinhole_intrinsics(isaac['camera'], *cfg['camera']['simulation_render_resolution'])
    layout = yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text()); layout['seed'] = 20261200
    vehicle = yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    (output/'model').mkdir(exist_ok=True)
    (output/'model/run_manifest.json').write_text(json.dumps(dict(
        schema='student_viewpoint_native_interface_probe_v1', config=cfg,
        layout_config=str(ROOT/'configs/planned_site_preview.yaml'), layout_seed=layout['seed'],
        effective_isaac_config=isaac, complete_mission_test=False), indent=2)+'\n')
    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    app = create_isolated_simulation_app(output/'isaac_runtime', role='student_'+args.mode)
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import make_velocity_backend
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
    from racer_rmappo.velocity_evaluation_pause import tensor_digest
    backend = None; result = dict(passed=False, mode=args.mode, complete_mission_test=False); exit_code = 2
    try:
        if args.mode == 'deployment':
            from racer_rmappo.observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3
            def forbidden(*a, **kw):
                raise AssertionError('deployment attempted to instantiate the rule pose expert')
            ObservedViewpointReferenceV3.__init__ = forbidden
        backend = make_velocity_backend(cfg, isaac, layout, VehicleLimits.from_config(vehicle),
                                        num_worlds=worlds, training=args.mode == 'train')
        obs, critic = backend.reset()
        assert obs['observed_global'].shape == (worlds, agents, 7, *cfg['student_viewpoint']['global_shape_zyx'])
        assert obs['neighbors'].shape == (worlds, agents, agents-1, 11)
        assert not any('teacher' in k or 'expert' in k for k in obs)
        assert torch.isfinite(obs['observed_global']).all()
        if args.mode == 'train':
            before = {k: v.clone() for k, v in obs.items()}
            labels = backend.pose_supervision(obs)
            assert set(labels) == {'teacher_poses', 'teacher_pose_mask'}
            for key, value in before.items(): torch.testing.assert_close(obs[key], value, rtol=0, atol=0)
            assert labels['teacher_pose_mask'].any()
            trainer = VelocityMAPPOTrainer(cfg, backend)
            old_goal = trainer.actor.goal_mean.weight.detach().clone()
            old_motion = trainer.actor.action_mean.weight.detach().clone()
            checkpoint = trainer.train(max_updates=1)
            samples = worlds*agents*cfg['ppo']['num_steps']
            assert trainer.update_index == 1 and trainer.agent_transitions == samples
            assert not torch.equal(old_goal, trainer.actor.goal_mean.weight)
            assert not torch.equal(old_motion, trainer.actor.action_mean.weight)
            metrics = json.loads((output/'model/metrics.jsonl').read_text().splitlines()[-1])
            assert metrics['loss/pose_imitation'] > 0
            actor = trainer.actor
            result.update(optimizer_updates=1, agent_transitions=samples, checkpoint=str(checkpoint),
                teacher_pose_calls=backend.pose_teacher.calls, teacher_velocity_labels=0,
                pose_labels_separate_from_observation=True, pose_and_motion_heads_updated=True,
                loss_pose_imitation=metrics['loss/pose_imitation'],
                pose_head_gradient_norm=metrics['optimization/goal_head_gradient_norm'])
        else:
            assert backend.pose_teacher is None
            saved = torch.load(args.checkpoint, map_location=backend.device, weights_only=True)
            actor = make_velocity_actor(cfg).to(backend.device).eval()
            actor.load_state_dict(saved['actor'], strict=True)
            hidden = actor.initial_hidden(worlds, agents, backend.device)
            goal_decisions, rows = 0, []
            for step in range(64):
                with torch.no_grad(): action, _, _, hidden = actor.step(obs, hidden, deterministic=True)
                obs, _, reward, done, info = backend.step(action)
                hidden = hidden*(~done[:, None, None])
                assert torch.isfinite(reward).all()
                assert info['reference_source'] == 'student_policy'
                assert not info['expert_pose_provider_active']
                goal_decisions += int(info['student_goal_selected'].sum())
                if step % 10 == 0:
                    rows.append(dict(step=step+1, position=info['position_local'].cpu().tolist(),
                        goal=info['reference_position_local'].cpu().tolist(),
                        yaw=info['reference_yaw_rad'].cpu().tolist(), action=action.cpu().tolist()))
            (output/'student_goal_trace.json').write_text(json.dumps(rows, indent=2)+'\n')
            result.update(optimizer_updates=0, expert_pose_queries=0, expert_constructor_forbidden=True,
                          student_goal_decisions=goal_decisions, checkpoint=str(args.checkpoint))
        # Selective reset on a non-fusion/non-scheduler step: the other world
        # advances normally, retaining its held goal, map and expert bookkeeping.
        # Test reset isolation from a clean, stable hover after an arbitrary
        # training rollout, where another world's legitimate collision would
        # otherwise make a selective-reset assertion ambiguous.
        obs, _ = backend.reset()
        if backend.pose_teacher is not None: backend.pose_supervision(obs)
        for _ in range(4):
            obs, _, _, done, _ = backend.step(torch.zeros(worlds, agents, 8, device=backend.device))
            assert not done.any()
        state_before = backend.episodes.steps.clone()
        held = backend.viewpoint_reference.positions[1].clone()
        other_map = tensor_digest(backend.mapper.state[1])
        teacher_other = (None if backend.pose_teacher is None else tensor_digest({
            k: v[1] for k, v in vars(backend.pose_teacher.reference).items()
            if isinstance(v, torch.Tensor) and v.shape[:2] == (worlds, agents)}))
        backend.episodes.steps[0] = cfg['timing']['episode_steps']-1
        obs, _, reward, done, _ = backend.step(torch.zeros(worlds, agents, 8, device=backend.device))
        assert done.tolist() == [True]+[False]*(worlds-1)
        assert backend.episodes.steps[0] == 0 and backend.episodes.steps[1] == state_before[1]+1
        assert not backend.viewpoint_reference.valid[0].any()
        torch.testing.assert_close(backend.viewpoint_reference.positions[1], held, rtol=0, atol=0)
        assert tensor_digest(backend.mapper.state[1]) == other_map
        if backend.pose_teacher is not None:
            assert not backend.pose_teacher.reference.initialized[0].any()
            assert teacher_other == tensor_digest({k: v[1] for k, v in vars(backend.pose_teacher.reference).items()
                if isinstance(v, torch.Tensor) and v.shape[:2] == (worlds, agents)})
        assert obs['goal_due'][0].all() and not obs['goal_due'][1].any()
        result.update(passed=True, worlds=worlds, agents_per_world=agents, independent_goal_map_teacher_reset_checked=True,
            actor_inputs_teacher_free=True, pose_source='student_policy',
            torch_cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        exit_code = 0
    except BaseException:
        result['exception'] = traceback.format_exc(); traceback.print_exc()
    finally:
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print('STUDENT_VIEWPOINT_CHECK '+json.dumps(result), flush=True)
        if backend is not None: backend.close()
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=exit_code)


if __name__ == '__main__': main()
