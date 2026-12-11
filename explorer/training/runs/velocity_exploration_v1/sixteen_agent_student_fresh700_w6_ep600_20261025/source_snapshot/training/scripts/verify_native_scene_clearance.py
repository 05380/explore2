#!/usr/bin/env python3
"""Inspect and raycast cloned collision fixtures using the original frozen builder.

No learning, policy flight or map updates. Raycasts are diagnostic truth only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--training-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for path in (a.source_root/'training', a.source_root/'third_party/OmniDrones'):
        sys.path.insert(0, str(path.resolve()))
    import numpy as np
    source = json.loads(a.training_report.read_text())
    report = dict(passed=False, checks={}, fixtures=[], raycasts=[], ppo_updates=0,
        training_report_sha256=hashlib.sha256(a.training_report.read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256((a.source_root/'training/racer_rmappo/isaac_vector_probe.py').read_bytes()).hexdigest())
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, anti_aliasing=0, fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    probe = None
    try:
        from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
        from racer_rmappo.native_trajectory import VehicleLimits
        from omni.isaac.core.utils.stage import get_current_stage
        from omni.physx import get_physx_scene_query_interface
        from pxr import Usd, UsdGeom, UsdPhysics
        import yaml
        limits = VehicleLimits.from_config(yaml.safe_load((a.source_root/'configs/exploration_v3_vehicle.yaml').read_text()))
        probe = IsaacVectorProbe(source['config'], limits, source['num_envs'])
        probe.step_hover()
        stage = get_current_stage()
        query = get_physx_scene_query_interface()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'], useExtentsHint=False, ignoreVisibility=True)
        for env_path in probe.env_paths:
            env_prim = stage.GetPrimAtPath(env_path)
            origin = np.array(UsdGeom.Xformable(env_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
            for ob in source['config']['scene']['obstacles']:
                path = env_path+'/Scene/'+ob['name'];prim = stage.GetPrimAtPath(path)
                box = cache.ComputeRelativeBound(prim, env_prim).ComputeAlignedRange()
                size = np.array(box.GetSize());center = np.array((box.GetMin()+box.GetMax())*.5)
                shape = ob.get('shape', 'box')
                enabled = prim.HasAPI(UsdPhysics.CollisionAPI) and bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
                expected_type = {'sphere': 'Sphere', 'cylinder': 'Cylinder', 'box': 'Cube'}[shape]
                verified = bool(enabled and prim.GetTypeName() == expected_type and np.allclose(size, ob['size_m'], atol=1e-5)
                    and np.allclose(center, ob['position_m'], atol=1e-5))
                report['fixtures'].append(dict(path=path, type=prim.GetTypeName(), size_m=size.tolist(), center_m=center.tolist(), verified=verified))
                if shape not in ('sphere', 'cylinder'): continue
                half = np.array(ob['size_m'])/2
                if not (half[0] == half[1] and (shape != 'sphere' or half[1] == half[2])):
                    raise ValueError('this native probe requires round curved fixtures')
                radius = half[0]
                for direction in ([1., 0., 0.], [0., 1., 0.], [2**-.5, 2**-.5, 0.]):
                    direction = np.array(direction)
                    start = origin+center+(radius+1)*direction
                    hit = query.raycast_closest(tuple(start), tuple(-direction), float(radius+1.1))
                    distance = float(hit['distance']) if hit.get('hit') else None
                    ok = bool(hit.get('hit') and hit['collision'] == path and abs(distance-1.) < .01)
                    report['raycasts'].append(dict(path=path, kind='surface_hit', distance_m=distance, expected_distance_m=1., verified=ok))
                if shape == 'sphere':
                    start = origin+center+np.array([2*radius, .9*radius, .9*radius])
                    hit = query.raycast_closest(tuple(start), (-1., 0., 0.), float(4*radius))
                    ok = not hit.get('hit') or hit['collision'] != path
                    report['raycasts'].append(dict(path=path, kind='box_corner_misses_sphere', verified=bool(ok)))
        report['checks'] = dict(all_cloned_fixtures_verified=bool(report['fixtures']) and all(x['verified'] for x in report['fixtures']),
            native_ray_surfaces_verified=bool(report['raycasts']) and all(x['verified'] for x in report['raycasts']),
            drone_envelopes=all(x['passed'] for x in probe.collision_geometry_checks),
            original_builder=report['builder_sha256'] == source['source_sha256']['training/racer_rmappo/isaac_vector_probe.py'])
        report['passed'] = all(report['checks'].values())
    except BaseException:
        report['exception'] = traceback.format_exc();traceback.print_exc()
    finally:
        if probe is not None: probe.close()
        (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=0 if report['passed'] else 2)
    raise SystemExit(0 if report['passed'] else 2)


if __name__ == '__main__': main()
