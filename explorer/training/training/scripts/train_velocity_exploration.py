#!/usr/bin/env python3
"""Train velocity_exploration_v1 in full random Isaac scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "training", ROOT / "third_party/OmniDrones"):
    sys.path.insert(0, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exploration_student_mid360_sixteen_agent_50hz.yaml")
    parser.add_argument("--num-worlds", type=int, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--layout-seed", type=int, default=None,
                        help="override the static scene-layout seed for a new layout pool")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--record-diagnostics", action="store_true",
                        help="save start checkpoint, pre-reset coverage, sampled motion and terminal events")
    parser.add_argument('--stream-diagnostics', action='store_true',
                        help='bounded-memory event logging and sparse three-world motion for long training')
    parser.add_argument('--save-start-checkpoint', action='store_true',
                        help='save the actual loaded learner state before sampling, including with streaming diagnostics')
    parser.add_argument('--evaluation-handshake-dir', type=Path,
                        help='pause at checkpoints until the periodic coordinator completes evaluation')
    parser.add_argument("--allow-reference-transfer", action="store_true",
                        help="explicitly adapt saved networks/optimizer to a different soft-reference mode")
    parser.add_argument('--allow-volume-transfer', action='store_true',
                        help='explicit 2D-to-volume feature/reward migration; retain networks, Adam and counters')
    parser.add_argument('--teacher-validation-report', type=Path,
                        help='matching full native validation receipt, required when training_teacher.enabled=true')
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument("--resume", type=Path, default=None)
    checkpoint_mode.add_argument(
        "--initialize-from", type=Path, default=None,
        help="transfer actor/critic weights across team sizes with fresh optimizer state",
    )
    args = parser.parse_args()
    if args.allow_reference_transfer and args.resume is None:
        parser.error("--allow-reference-transfer requires --resume")
    if args.allow_volume_transfer and args.resume is None:
        parser.error('--allow-volume-transfer requires --resume')
    if args.stream_diagnostics and args.record_diagnostics:
        parser.error('choose either full short-run diagnostics or bounded streaming diagnostics')

    import yaml
    from racer_rmappo.velocity_exploration_contract import (
        load_velocity_exploration_config, resize_pinhole_intrinsics,
    )

    experiment = load_velocity_exploration_config(args.config)
    teacher_validation = None
    if experiment.get('training_teacher', {}).get('enabled', False):
        if args.teacher_validation_report is None:
            parser.error('training_teacher requires --teacher-validation-report before guided PPO can run')
        from racer_rmappo.velocity_imitation import validate_teacher_receipt
        try:
            teacher_validation = validate_teacher_receipt(args.teacher_validation_report, experiment['training_teacher'])
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    worlds = int(args.num_worlds or experiment["parallelism"]["initial_worlds"])
    if worlds < 1:
        parser.error("--num-worlds must be positive")
    agents = int(experiment["scenario"]["agents_per_world"])
    if args.output_dir is not None:
        experiment["training"]["output_dir"] = str(args.output_dir.resolve())
    output = Path(experiment["training"]["output_dir"])
    if not output.is_absolute(): output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "checkpoint_final.pt").exists() or (output / "metrics.jsonl").exists():
        parser.error(f"output directory already contains training results: {output}")

    isaac = yaml.safe_load((ROOT / "configs/isaac_single.yaml").read_text())
    layout = yaml.safe_load((ROOT / "configs/planned_site_preview.yaml").read_text())
    if args.layout_seed is not None:
        layout["seed"] = int(args.layout_seed)
    vehicle = yaml.safe_load((ROOT / "configs/exploration_v3_vehicle.yaml").read_text())
    isaac["scene"].update(
        size_m=[150.0, 150.0, 5.0], flight_bounds_min_m=[-74.5, -74.5, 0.5],
        flight_bounds_max_m=[74.5, 74.5, 4.5], spawn_position_m=[0.0, 0.0, 1.5], obstacles=[],
    )
    from racer_rmappo.velocity_timing import configure_native_timing
    configure_native_timing(isaac, experiment['timing'])
    isaac["control"]["max_yaw_acceleration_rps2"] = 2.0
    from racer_rmappo.mid360_contract import configure_native_perception, configure_vehicle_geometry
    configure_native_perception(isaac, experiment)
    configure_vehicle_geometry(vehicle, experiment)
    manifest = {
        "schema": "velocity_exploration_v1_run", "worlds": worlds, "agents_per_world": agents,
        "curriculum": False, "config": experiment, "isaac_config": str(ROOT / "configs/isaac_single.yaml"),
        "layout_config": str(ROOT / "configs/planned_site_preview.yaml"), "layout_seed": int(layout["seed"]),
        "max_updates": args.max_updates,
        "record_diagnostics": args.record_diagnostics,
        "stream_diagnostics": args.stream_diagnostics,
        "allow_reference_transfer": args.allow_reference_transfer,
        'allow_volume_transfer': args.allow_volume_transfer,
        "teacher_validation": teacher_validation,
        "effective_isaac_config": isaac,
        "resume": str(args.resume.resolve()) if args.resume is not None else None,
        "initialize_from": (
            str(args.initialize_from.resolve()) if args.initialize_from is not None else None
        ),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    app = create_isolated_simulation_app(output/'isaac_runtime',role='train')
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import make_velocity_backend
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer

    backend = None
    diagnostics = None
    exit_code = 2
    try:
        backend = make_velocity_backend(
            experiment, isaac, layout, VehicleLimits.from_config(vehicle), num_worlds=worlds, training=True
        )
        if experiment.get('training_teacher', {}).get('enabled', False):
            if backend.flight_model_contract != teacher_validation['flight_model_contract']:
                raise ValueError('teacher validation/runtime flight model differs')
            from racer_rmappo.observed_viewpoint_teacher import ObservedViewpointTeacher
            backend.training_teacher = ObservedViewpointTeacher(
                backend.mapper, experiment['vehicle'], isaac['camera'], policy_hz=experiment['timing']['policy_hz'],
                gamma_per_second=experiment['ppo']['gamma_per_second'], settings=experiment['training_teacher'])
        trainer = VelocityMAPPOTrainer(experiment, backend)
        if args.resume is not None:
            trainer.load(args.resume, allow_reference_transfer=args.allow_reference_transfer,
                         allow_volume_transfer=args.allow_volume_transfer)
        elif args.initialize_from is not None:
            trainer.initialize_weights(args.initialize_from)
        if args.record_diagnostics or args.save_start_checkpoint:
            trainer.save("checkpoint_start.pt")
        if args.record_diagnostics:
            from racer_rmappo.velocity_training_diagnostics import VelocityTrainingDiagnostics
            steps = int(experiment["ppo"]["num_steps"])
            updates = int(args.max_updates or 1)
            diagnostics = VelocityTrainingDiagnostics(
                output, worlds, agents, experiment["timing"]["policy_hz"],
                snapshot_steps=[steps * i for i in range(4, updates + 1, 4)] + [steps * updates],
                dimensions=experiment["vehicle"]["dimensions_m"],
                volume_reference=backend.volume_reference,
            )
            backend.diagnostic_observer = diagnostics
        elif args.stream_diagnostics:
            from racer_rmappo.velocity_training_diagnostics import VelocityStreamingDiagnostics
            diagnostics = VelocityStreamingDiagnostics(output, worlds, agents,
                experiment['timing']['policy_hz'], dimensions=experiment['vehicle']['dimensions_m'])
            backend.diagnostic_observer = diagnostics
        pause = None
        if args.evaluation_handshake_dir is not None:
            from racer_rmappo.velocity_evaluation_pause import PeriodicEvaluationPause
            pause = PeriodicEvaluationPause(args.evaluation_handshake_dir, backend,
                minimum_free_gib=experiment['training'].get('evaluation_min_free_vram_gib', 7.))
        checkpoint = trainer.train(max_updates=args.max_updates, on_checkpoint=pause)
        if diagnostics is not None:
            diagnostics.write()
        import torch
        (output / "completed.json").write_text(json.dumps({
            "passed": True, "checkpoint": str(checkpoint), "updates": trainer.update_index,
            "agent_transitions": trainer.agent_transitions,
            "torch_cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "torch_cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }, indent=2) + "\n")
        exit_code = 0
    except BaseException:
        (output / "failure.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if backend is not None and getattr(backend, 'training_teacher', None) is not None:
            teacher = backend.training_teacher
            (output/'teacher_events.json').write_text(json.dumps(dict(
                settings=teacher.cfg, timings=teacher.timings, events=teacher.events,
                context='labels and rewards on PPO-owned rollouts; not teacher-controlled evaluation'), indent=2)+'\n')
        if diagnostics is not None and exit_code != 0:
            try:
                diagnostics.write()
            except Exception:
                traceback.print_exc()
        if backend is not None:
            backend.close()
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=exit_code)


if __name__ == "__main__":
    main()

