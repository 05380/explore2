#!/usr/bin/env python3
"""Native RTX return-contract fixtures. No training or ground-truth map inputs."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import traceback
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import yaml
    cfg = yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    camera = dict(cfg['camera'], depth_return_contract='isaac_rtx_positive_inf_miss_v1', render_min_depth_m=.01)
    report = dict(schema='isaac_depth_return_contract_v1', passed=False, training=False,
                  config=dict(camera=camera), cases=[], checks={})
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    sensor = None
    code = 2
    try:
        from omni.isaac.core.simulation_context import SimulationContext
        from omni.isaac.core.utils.stage import get_current_stage
        from pxr import UsdGeom, Gf
        from racer_rmappo.d455m_sensor import FixedBodyD455MSensor
        from racer_rmappo.depth_returns import depth_return_counts
        from racer_rmappo.exploration_mapping import MapSpec, ObservedVoxelMap, FrameStamp, FREE, OCCUPIED, UNKNOWN
        sim = SimulationContext(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=.05,
                                backend='torch', device='cuda:0')
        stage = get_current_stage()
        parent = UsdGeom.Xform.Define(stage, '/World/ProbeBody')
        parent.AddTranslateOp().Set(Gf.Vec3d(0., 0., 2.5))
        box = UsdGeom.Cube.Define(stage, '/World/Fixture')
        box.CreateSizeAttr(1.)
        move = box.AddTranslateOp()
        box.AddScaleOp().Set(Gf.Vec3d(.04, 20., 20.))
        move.Set(Gf.Vec3d(-5., 0., 2.5))
        sensor = FixedBodyD455MSensor(camera, '/World/ProbeBody', sim)
        sim.reset()
        sensor.initialize()
        import omni.replicator.core as rep
        params = rep.AnnotatorRegistry.get_annotator('CameraParams', device='cpu')
        params.attach(sensor.render_product_path)
        spec = MapSpec((0., -5., 0.), (48, 40, 20), .25)
        for sequence, (name, surface) in enumerate([
            ('empty', None), ('visible_wall', 3.1), ('beyond_range', 12.1),
            ('near_blind_zone_occluder', .1), ('empty_after_obstacle_removed', None),
        ]):
            move.Set(Gf.Vec3d(-5. if surface is None else .25+surface+.02, 0., 2.5))
            before = sim.current_time_step_index
            raw = sensor.capture(warmup_frames=8)
            axial = raw['distance_to_image_plane'].numpy()
            radial = raw['distance_to_camera'].numpy()
            mapper = ObservedVoxelMap(spec, name)
            result = mapper.fuse(axial, [0., 0., 2.5], [1., 0., 0., 0.], camera,
                                 FrameStamp(name, 'camera', 0, 0.), stride=8)
            snap = mapper.snapshot()
            # Assertions only: fixture truth is never supplied to the mapper.
            points = {'before_wall': [2., 0., 2.5], 'surface': [3.35, 0., 2.5],
                      'behind_wall': [4.5, 0., 2.5], 'near_far_clip': [9.8, 0., 2.5],
                      'past_far_clip': [10.8, 0., 2.5]}
            states = {k: int(snap.state[spec.index(v)]) for k, v in points.items()}
            centre = axial[176:184, 312:328]
            checks = dict(render_did_not_step=before == sim.current_time_step_index)
            if surface is None or surface > 10.:
                checks.update(no_hit_encoding=bool(np.isposinf(centre).all()),
                              free_in_range=states['before_wall']==FREE and states['near_far_clip']==FREE,
                              no_fake_endpoint=not np.any(snap.state==OCCUPIED),
                              outside_range_unknown=states['past_far_clip']==UNKNOWN)
            elif surface < .2:
                checks.update(blind_zone_occluder_not_miss=bool(np.isfinite(centre).all() and (centre < .2).all()),
                              invalid_has_no_free_evidence=not mapper.sensor_seen.any())
            else:
                checks.update(surface_depth=bool(np.allclose(centre, surface, atol=.01)),
                              front_free=states['before_wall']==FREE,
                              hit_occupied=states['surface']==OCCUPIED,
                              occluded_unknown=states['behind_wall']==UNKNOWN)
            params_data = params.get_data()
            near_far = np.asarray(params_data['cameraNearFar']).tolist()
            checks['render_clip_verified'] = bool(np.allclose(near_far, [.01, 10.], atol=1e-6))
            np.savez_compressed(args.output/(name+'.npz'), depth=axial, radial=radial,
                state=snap.state, seen=snap.sensor_seen, position=[0.,0.,2.5], quaternion=[1.,0.,0.,0.])
            row = dict(name=name, raw_positive_inf=int(np.isposinf(axial).sum()),
                       return_counts=depth_return_counts(axial, camera), fusion=asdict(result),
                       states=states, checks=checks, rendered_near_far_m=near_far)
            report['cases'].append(row)
            print('DEPTH_RETURN_CASE='+json.dumps(row), flush=True)
        report['checks']['native_fixtures'] = all(all(r['checks'].values()) for r in report['cases'])
        invalid = mapper.fuse(np.full_like(axial, np.inf), [0.,0.,2.5], [1.,0.,0.,0.], camera,
            FrameStamp(mapper.episode_id, 'camera', 1, 1.), stride=8, frame_valid=False)
        report['checks']['injected_invalid_frame_rejected'] = not invalid.accepted
        report['passed'] = all(report['checks'].values())
        code = 0 if report['passed'] else 2
        params.detach([sensor.render_product_path])
    except BaseException:
        report['exception'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if sensor is not None:
            sensor.close()
        sources = ['training/racer_rmappo/depth_returns.py', 'training/racer_rmappo/exploration_mapping.py',
                   'training/racer_rmappo/d455m_sensor.py', 'training/scripts/diagnose_isaac_depth_returns.py']
        report['source_sha256'] = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('DEPTH_RETURN_RESULT='+json.dumps(dict(passed=report['passed'], checks=report['checks'])), flush=True)
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=code)

if __name__ == '__main__':
    main()
