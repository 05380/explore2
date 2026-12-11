#!/usr/bin/env python3
"""Bounded vector physics + real depth + separate maps benchmark; no PPO updates."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'training', ROOT/'third_party/OmniDrones'):
    sys.path.insert(0, str(path))


def gpu():
    used, total = subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,memory.total',
        '--format=csv,noheader,nounits'], text=True).strip().split(',')
    return dict(used_mib=int(used), total_mib=int(total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--task-config', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--seconds', type=int, default=3)
    parser.add_argument('--smoke-with-contention', action='store_true', help='Exclude timings from throughput comparisons')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.num_envs not in (1,2,4,8) or not 1 <= args.seconds <= 10:
        parser.error('bounded probe supports 1/2/4/8 worlds for 1..10 seconds')
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    task = yaml.safe_load(args.task_config.read_text())
    report = dict(schema='isaac_vector_probe_v1', passed=False, num_envs=args.num_envs,
        ppo_updates=0, candidate_pipeline_attached=False, config=cfg, task_config=task,
        performance_comparable=not args.smoke_with_contention,
        gpu_before=gpu(), checks={}, profile=[], frames=[])
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe = None
    code = 2
    try:
        import torch
        from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
        from racer_rmappo.native_trajectory import VehicleLimits
        from racer_rmappo.exploration_mapping import MapSpec, ObservedVoxelMap, FrameStamp
        limits = VehicleLimits.from_config(yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text()))
        probe = IsaacVectorProbe(cfg, limits, args.num_envs)
        # Warm controller/CUDA kernels before the timed interval.
        for _ in range(20):
            probe.step_hover()
        report["warmup_sim_seconds"] = 1
        mc, sc = task['map'], task['sensor']
        spec = MapSpec(tuple(mc['origin']), tuple(mc['shape']), mc['resolution'], mc['frame_id'])
        maps = {}
        for name in probe.ids:
            maps[name] = ObservedVoxelMap(spec, name+'_episode0')
            maps[name].add_surveyed_launch_box(mc['surveyed_launch_min_m'], mc['surveyed_launch_max_m'])
        sequence = 0
        def capture(warmup):
            nonlocal sequence
            t0 = time.perf_counter()
            before = probe.state().cpu().numpy()
            raw = probe.depth.capture(warmup)
            assert np.array_equal(before, probe.state().cpu().numpy())
            t1 = time.perf_counter()
            local = probe.state(local=True).cpu().numpy()
            for i, name in enumerate(probe.ids):
                depth = raw['sources'][name]['depth'][sc['kind']].numpy()
                result = maps[name].fuse(depth, local[i,:3], local[i,3:7], cfg['camera'],
                    FrameStamp(maps[name].episode_id, name, sequence, probe.timing.physics_time_s),
                    kind=sc['kind'], stride=sc['pixel_stride'])
                if sequence in (0, args.seconds*5):
                    np.savez_compressed(args.output/f'{name}_{sequence:04d}.npz',depth=depth,state=maps[name].snapshot().state,
                        position=local[i,:3],quaternion=local[i,3:7])
                report['frames'].append(dict(env=name,sequence=sequence,fusion=asdict(result)))
            sequence += 1
            return dict(render_and_copy_s=t1-t0, fusion_s=time.perf_counter()-t1)
        capture(cfg['camera']['warmup_render_frames'])
        report['gpu_initialized'] = gpu()
        max_error = 0.
        started = time.perf_counter()
        for control in range(args.seconds*20):
            t0 = time.perf_counter()
            max_error = max(max_error, probe.step_hover())
            elapsed = time.perf_counter()-t0
            if (control+1)%4 == 0:
                row = capture(1)
                row['last_control_step_s'] = elapsed
                report['profile'].append(row)
        wall = time.perf_counter()-started
        report['gpu_after'] = gpu()
        # Sensor isolation: add a visible marker ONLY to env_0 after timing.
        # Fixture geometry is for this assertion, never supplied to map fusion.
        from omni.isaac.core.utils.stage import get_current_stage
        from pxr import UsdGeom, Gf
        baseline = probe.depth.capture(8)
        marker = UsdGeom.Cube.Define(get_current_stage(), probe.env_paths[0]+'/IsolationMarker')
        marker.CreateSizeAttr(1.)
        marker.AddTranslateOp().Set(Gf.Vec3d(4.,0.,2.5))
        marker.AddScaleOp().Set(Gf.Vec3d(.2,1.,1.))
        marked = probe.depth.capture(8)
        center = (slice(176,184), slice(312,328))
        old0 = baseline['sources']['env_0']['depth'][sc['kind']].numpy()[center]
        new0 = marked['sources']['env_0']['depth'][sc['kind']].numpy()[center]
        report['checks']['marker_only_in_own_camera'] = bool(np.isfinite(new0).all() and np.median(new0)<4. and not np.allclose(old0,new0,atol=.01))
        report['checks']['other_cameras_unchanged'] = all(np.allclose(
            baseline['sources'][name]['depth'][sc['kind']].numpy(),
            marked['sources'][name]['depth'][sc['kind']].numpy(),atol=1e-4,rtol=1e-5,equal_nan=True)
            for name in probe.ids[1:])
        # A reset must not advance the clock or alter another world's state/map.
        before = probe.state().cpu().numpy()
        other_maps = {name: m.log_odds.copy() for name,m in maps.items() if name!='env_0'}
        clock_before = probe.timing.snapshot()
        probe.reset_indices([0])
        maps['env_0'].reset('env_0_episode1')
        after = probe.state().cpu().numpy()
        report['checks'].update(
            articulation_shape=list(probe.drone.shape)==[args.num_envs,1],
            one_shared_clock=probe.timing.physics_steps==(args.seconds+1)*120,
            render_never_steps_physics=probe.timing.render_physics_steps==0,
            independent_partial_reset=np.array_equal(before[1:],after[1:]) and probe.timing.snapshot()==clock_before,
            other_maps_unchanged=all(np.array_equal(v,maps[k].log_odds) for k,v in other_maps.items()),
            reset_map_isolated=not maps['env_0'].sensor_seen.any(),
            distinct_map_arrays=len({m.log_odds.ctypes.data for m in maps.values()})==args.num_envs,
            distinct_camera_products=len({s.render_product_path for s in probe.depth.sensors.values()})==args.num_envs,
            native_hover_tracking=max_error<=.15,
            observed_depth_all_worlds=all(any(r['fusion']['new_sensor_voxels']>0 for r in report['frames'] if r['env']==name) for name in probe.ids))
        report['metrics'] = dict(wall_s=wall,sim_seconds_per_world=args.seconds,
            aggregate_env_sim_seconds_per_wall_second=args.num_envs*args.seconds/wall,
            aggregate_sensor_frames_per_wall_second=args.num_envs*args.seconds*5/wall,
            render_copy_median_s=float(np.median([r['render_and_copy_s'] for r in report['profile']])),
            fusion_batch_median_s=float(np.median([r['fusion_s'] for r in report['profile']])),
            max_hover_error_m=max_error)
        report['physics_timing'] = probe.timing.report()
        report['passed'] = all(report['checks'].values())
        code = 0 if report['passed'] else 2
    except BaseException:
        report['exception'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if probe is not None:
            probe.close()
        names = ['isaac_vector_probe','shared_depth','d455m_sensor','depth_returns','exploration_mapping','physics_timing']
        files = [ROOT/f'training/racer_rmappo/{name}.py' for name in names]+[Path(__file__), args.config, args.task_config]
        report['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('VECTOR_PROBE_RESULT='+json.dumps({k:report[k] for k in ('passed','num_envs','checks')}) ,flush=True)
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=code)

if __name__ == '__main__':
    main()
