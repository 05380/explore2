#!/usr/bin/env python3
"""Persistent Isaac viewer for an illustrative site, independent of PPO.

Only local USD primitives and materials are used. No policy, physics scene,
map fusion or swarm simulation is started. Exported USD/JSON record this scope.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("overview", "top", "street")
sys.path.insert(0, str(ROOT / "training"))
from racer_rmappo.planned_scene_layout import make_irregular_layout


def make_layout(cfg):
    """Deterministic layout with clear roads and non-overlapping tree crowns."""
    if cfg.get("layout_style") == "irregular_clustered_v1":
        return make_irregular_layout(cfg)
    rng = random.Random(int(cfg["seed"]))
    half_x, half_y = (float(v) / 2 for v in cfg["world_size_m"][:2])
    road_width = float(cfg["road_width_m"])
    roads = [(0.0, 0.0, 7.0, 2 * half_y)]
    roads += [(0.0, float(y), 2 * half_x, road_width) for y in cfg["road_y_m"]]
    buildings, walls, trees = [], [], []
    sites = [(x, y) for y in cfg["house_rows_m"] for x in cfg["house_columns_m"]]
    if not 0 <= int(cfg["buildings"]) <= len(sites):
        raise ValueError("buildings exceeds the configured house sites")
    for x, y in sites[:int(cfg["buildings"])]:
        buildings.append(dict(x=float(x), y=float(y),
                              width=rng.uniform(*cfg["house_width_range_m"]),
                              depth=rng.uniform(*cfg["house_depth_range_m"]),
                              eaves=rng.uniform(*cfg["house_eaves_range_m"]),
                              palette=rng.randrange(3)))
    for i in range(int(cfg["walls"])):
        if i >= len(buildings):
            raise ValueError("walls cannot exceed building count")
        house = buildings[i]
        walls.append(dict(x=house["x"], y=house["y"] + house["depth"] / 2 + 2.0,
                          width=house["width"] + 2.0, depth=0.25, height=1.3))

    def overlaps_rect(x, y, radius, rectangle):
        rx, ry, width, depth = rectangle
        dx = max(abs(x - rx) - width / 2, 0.0)
        dy = max(abs(y - ry) - depth / 2, 0.0)
        return dx * dx + dy * dy < radius * radius

    excluded = list(roads)
    excluded += [(h["x"], h["y"], h["width"] + 2.5, h["depth"] + 3.5) for h in buildings]
    excluded += [(w["x"], w["y"], w["width"], w["depth"]) for w in walls]
    for _ in range(100000):
        if len(trees) == int(cfg["trees"]):
            break
        radius = rng.uniform(*cfg["tree_radius_range_m"])
        margin = radius + float(cfg["tree_clearance_m"])
        x, y = rng.uniform(-half_x + margin, half_x - margin), rng.uniform(-half_y + margin, half_y - margin)
        if any(overlaps_rect(x, y, margin, rect) for rect in excluded):
            continue
        if any((x - t["x"])**2 + (y - t["y"])**2 < (margin + t["radius"])**2 for t in trees):
            continue
        trees.append(dict(x=x, y=y, radius=radius,
                          height=rng.uniform(*cfg["tree_height_range_m"]),
                          evergreen=rng.random() < 0.35, palette=rng.randrange(3)))
    if len(trees) != int(cfg["trees"]):
        raise ValueError("Could not place requested trees without overlaps")
    return dict(buildings=buildings, trees=trees, walls=walls, roads=roads)


def build_stage(stage, cfg, layout):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().customLayerData = {
        "scope": "PLANNED SCENE PREVIEW - illustrative layout, not a trained exploration system",
        "seed": int(cfg["seed"]), "training_backend_connected": False,
    }
    colors = {
        "grass": (0.25, 0.34, 0.18), "road": (0.12, 0.14, 0.15),
        "paving": (0.58, 0.58, 0.51), "line": (0.87, 0.82, 0.59),
        "wall0": (0.77, 0.73, 0.63), "wall1": (0.61, 0.67, 0.65),
        "wall2": (0.79, 0.79, 0.74), "roof0": (0.40, 0.16, 0.09),
        "roof1": (0.14, 0.19, 0.23), "roof2": (0.30, 0.27, 0.22),
        "window": (0.12, 0.27, 0.34), "door": (0.23, 0.16, 0.10),
        "trunk": (0.22, 0.13, 0.06), "leaf0": (0.16, 0.31, 0.09),
        "leaf1": (0.23, 0.39, 0.12), "leaf2": (0.10, 0.25, 0.15),
        "boundary": (0.10, 0.55, 0.69),
    }
    materials = {}
    for name, color in colors.items():
        mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.82)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = mat

    def finish(shape, position, scale, material):
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3d(*scale))
        shape.CreateDisplayColorAttr().Set([Gf.Vec3f(*colors[material])])
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[material])
        return shape

    def box(path, position, size, material):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        return finish(cube, position, size, material)

    sx, sy, _ = cfg["world_size_m"]
    box("/World/Ground", (0.0, 0.0, -0.12), (sx, sy, 0.24), "grass")
    for i, (x, y, w, d) in enumerate(layout["roads"]):
        box(f"/World/Roads/Road{i}", (x, y, 0.018), (w, d, 0.03), "road")
        for j, along in enumerate(range(-70, 71, 7)):
            if i == 0:
                if any(abs(along - ry) < 4 for ry in cfg["road_y_m"]):
                    continue
                p, size = (x, float(along), 0.036), (0.14, 2.6, 0.008)
            else:
                if abs(along) < 5:
                    continue
                p, size = (float(along), y, 0.036), (2.6, 0.14, 0.008)
            box(f"/World/Roads/Marks{i}/Dash{j}", p, size, "line")
    for i, h in enumerate(layout["buildings"]):
        root = f"/World/Buildings/House{i:02d}"
        x, y, w, d, e = (h[k] for k in ("x", "y", "width", "depth", "eaves"))
        transform = UsdGeom.Xform.Define(stage, root)
        transform.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.))
        transform.AddRotateZOp().Set(float(h.get("yaw_deg", 0.)))
        x, y = 0., 0.
        palette = h["palette"]
        box(root + "/Apron", (x, y, 0.025), (w + 1.3, d + 1.3, 0.05), "paving")
        box(root + "/Walls", (x, y, e / 2), (w, d, e), f"wall{palette}")
        roof = UsdGeom.Mesh.Define(stage, root + "/Roof")
        a, b, rise = w / 2 + 0.35, d / 2 + 0.35, float(cfg["house_roof_rise_m"])
        roof.CreatePointsAttr([(-a, -b, e), (a, -b, e), (a, b, e), (-a, b, e),
                              (0, -b, e + rise), (0, b, e + rise)])
        roof.CreateFaceVertexCountsAttr([4, 4, 3, 3, 4])
        roof.CreateFaceVertexIndicesAttr([0, 3, 5, 4, 4, 5, 2, 1, 0, 4, 1, 3, 2, 5, 0, 1, 2, 3])
        roof.CreateSubdivisionSchemeAttr("none")
        roof.CreateDoubleSidedAttr(True)
        finish(roof, (x, y, 0), (1.0, 1.0, 1.0), f"roof{palette}")
        box(root + "/Door", (x, y - d / 2 - 0.025, 1.0), (0.85, 0.05, 2.0), "door")
        for j, offset in enumerate((-w * 0.30, w * 0.30)):
            for side in (-1, 1):
                box(root + f"/Window{j}_{'Front' if side < 0 else 'Back'}",
                    (x + offset, y + side * (d / 2 + 0.025), 1.7), (1.2, 0.05, 0.85), "window")
        for side in (-1, 1):
            box(root + f"/Window{'West' if side < 0 else 'East'}",
                (x + side * (w / 2 + 0.025), y, 1.7), (0.05, 1.5, 0.85), "window")
    for i, w in enumerate(layout["walls"]):
        root = f"/World/Walls/Wall{i:02d}"
        transform = UsdGeom.Xform.Define(stage, root)
        transform.AddTranslateOp().Set(Gf.Vec3d(w["x"], w["y"], 0.))
        transform.AddRotateZOp().Set(float(w.get("yaw_deg", 0.)))
        box(root + "/Body", (0., 0., w["height"] / 2),
            (w["width"], w["depth"], w["height"]), "wall1")
    for i, t in enumerate(layout["trees"]):
        root = f"/World/Trees/Tree{i:03d}"
        x, y, h, r = (t[k] for k in ("x", "y", "height", "radius"))
        trunk = UsdGeom.Cylinder.Define(stage, root + "/Trunk")
        trunk.CreateRadiusAttr(0.18)
        trunk.CreateHeightAttr(h * 0.65)
        trunk.CreateAxisAttr("Z")
        finish(trunk, (x, y, h * 0.325), (1.0, 1.0, 1.0), "trunk")
        if t["evergreen"]:
            for j, (bottom, height, radius) in enumerate(((0.2*h, 0.62*h, r), (0.48*h, 0.52*h, 0.74*r))):
                crown = UsdGeom.Cone.Define(stage, root + f"/Crown{j}")
                crown.CreateRadiusAttr(radius)
                crown.CreateHeightAttr(height)
                crown.CreateAxisAttr("Z")
                finish(crown, (x, y, bottom + height/2), (1.0, 1.0, 1.0), f"leaf{t['palette']}")
        else:
            crown = UsdGeom.Sphere.Define(stage, root + "/Crown")
            crown.CreateRadiusAttr(1.0)
            finish(crown, (x, y, 0.71*h), (r, r, 0.29*h), f"leaf{t['palette']}")
    for i, (p, size) in enumerate((
        ((0, -sy/2, 0.035), (sx, 0.20, 0.025)), ((0, sy/2, 0.035), (sx, 0.20, 0.025)),
        ((-sx/2, 0, 0.035), (0.20, sy, 0.025)), ((sx/2, 0, 0.035), (0.20, sy, 0.025)),
    )):
        box(f"/World/Boundary/Edge{i}", p, size, "boundary")
    sun = UsdLux.DistantLight.Define(stage, "/World/Lighting/Sun")
    sun.CreateIntensityAttr(2200.0)
    sun.CreateAngleAttr(1.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, -25))
    sky = UsdLux.DomeLight.Define(stage, "/World/Lighting/Sky")
    sky.CreateIntensityAttr(650.0)
    sky.CreateColorAttr(Gf.Vec3f(0.78, 0.86, 1.0))
    for name, view in cfg["cameras"].items():
        camera = UsdGeom.Camera.Define(stage, f"/World/Views/{name}")
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(float(view["focal_length_mm"]))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1500.0))
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view["eye"]), Gf.Vec3d(*view["target"]), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(matrix.GetInverse())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/planned_site_preview.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Override the reproducible layout seed")
    parser.add_argument("--layout-only", action="store_true", help="Write layout JSON only; no Isaac preview")
    parser.add_argument("--output", type=Path, default=None, help="New directory for USD, layout and captures")
    parser.add_argument("--view", choices=VIEWS, default="overview")
    parser.add_argument("--headless", action="store_true", help="Export/capture and exit; default opens a persistent GUI")
    parser.add_argument("--capture-all", action="store_true", help="Save one PNG per preset view")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    layout = make_layout(cfg)
    output = (args.output or ROOT / "runs/scene_previews" / datetime.now().strftime("planned_%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(scope="PLANNED SCENE PREVIEW / 规划场景预览", training_backend_connected=False,
                    description="Illustrative houses, trees and roads; no trained navigation, map fusion or swarm backend.",
                    config=cfg, layout=layout)
    (output / "layout.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.layout_only:
        print(f"LAYOUT_OUTPUT={output}", flush=True)
        return
    from omni.isaac.kit import SimulationApp
    app = SimulationApp(dict(headless=args.headless, width=1920, height=1080,
                             window_width=1600, window_height=1000, multi_gpu=False,
                             anti_aliasing=1, fast_shutdown=False))
    exit_code, window = 0, None
    try:
        import omni.usd
        import omni.timeline
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        stage = omni.usd.get_context().get_stage()
        build_stage(stage, cfg, layout)
        if cfg.get("layout_style") == "irregular_clustered_v1":
            from racer_rmappo.planned_scene_layout import audit_usd_layout
            geometry_audit = audit_usd_layout(stage, cfg, layout)
            (output / "geometry_audit.json").write_text(json.dumps(geometry_audit, indent=2) + "\n")
            if not geometry_audit["passed"]:
                raise RuntimeError("USD layout geometry differs from the declared placement")
        omni.timeline.get_timeline_interface().stop()
        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError("Isaac did not create a viewport")
        viewport.set_texture_resolution((1920, 1080))
        from omni.kit.viewport.actions.actions import toggle_grid_visibility, toggle_axis_visibility
        toggle_grid_visibility(viewport, visible=False)
        toggle_axis_visibility(viewport, visible=False)

        def select_view(name):
            viewport.set_active_camera(f"/World/Views/{name}")

        select_view(args.view)
        stage.Export(str(output / "planned_site.usda"))
        print(f"PREVIEW_OUTPUT={output}", flush=True)
        print("PLANNED SCENE PREVIEW | 150 x 150 m | illustrative layout; no training backend", flush=True)
        print(f"COUNTS houses={len(layout['buildings'])} trees={len(layout['trees'])} walls={len(layout['walls'])}", flush=True)
        for _ in range(90):
            app.update()
        if args.capture_all or args.headless:
            for name in (VIEWS if args.capture_all else (args.view,)):
                select_view(name)
                for _ in range(45):
                    app.update()
                path = output / f"planned_{name}.png"
                capture = capture_viewport_to_file(viewport, str(path))
                task = asyncio.ensure_future(capture.wait_for_result())
                deadline = time.monotonic() + 60
                while not task.done():
                    if time.monotonic() > deadline:
                        task.cancel()
                        raise TimeoutError(f"Timed out saving {path}")
                    app.update()
                task.result()
                # Kit resolves the capture future before its asynchronous PNG
                # writer has necessarily finished. Wait for the PNG end chunk.
                while True:
                    if path.exists() and path.stat().st_size >= 12:
                        with path.open("rb") as stream:
                            stream.seek(-12, 2)
                            if stream.read() == b"\x00\x00\x00\x00IEND\xaeB`\x82":
                                break
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"PNG writer did not finish: {path}")
                    app.update()
                    time.sleep(0.02)
                print(f"PREVIEW_CAPTURE={path}", flush=True)
            select_view(args.view)
        if not args.headless:
            import omni.ui as ui
            window = ui.Window("RACER | PLANNED SCENE PREVIEW", width=405, height=235)
            with window.frame:
                with ui.VStack(spacing=8):
                    ui.Label("PLANNED SCENE / 规划场景预览", height=28)
                    ui.Label(f"150 x 150 m | {len(layout['buildings'])} houses | {len(layout['trees'])} trees", height=24)
                    ui.Label("Flight band: 0.5 - 4.5 m\nIllustrative layout; not connected to PPO or mapping.", word_wrap=True, height=45)
                    with ui.HStack(height=30, spacing=6):
                        for name in VIEWS:
                            ui.Button(name.title(), clicked_fn=lambda n=name: select_view(n))
                    ui.Label("Choose a view, then take a desktop screenshot.\nClose Isaac or press Ctrl+C in the terminal to exit.", word_wrap=True)
            print("PREVIEW_READY: use Overview / Top / Street; window stays open until closed.", flush=True)
            while app.is_running():
                app.update()
                time.sleep(0.01)
        print("PREVIEW_RESULT=PASS", flush=True)
    except KeyboardInterrupt:
        print("PREVIEW_CLOSED_BY_USER", flush=True)
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        if window is not None:
            window.destroy()
        sys.path.insert(0, str(ROOT / "training/racer_rmappo"))
        from isaac_runtime import close_simulation_app_safely
        close_simulation_app_safely(app, hard_exit_after_shutdown=True, process_exit_code=exit_code)


if __name__ == "__main__":
    main()
