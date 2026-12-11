#!/usr/bin/env python3
"""Build an offline browser viewer from completed, recorded Isaac evaluations.

This exporter runs on the CPU, never loads policy weights, and never starts Isaac.
The generated HTML contains its data and works without a server or network access.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from render_velocity_evaluation import load_geometry, recorded_episode


def bits(array):
    return base64.b64encode(np.packbits(array.reshape(-1), bitorder="little").tobytes()).decode("ascii")


def portable(value):
    """Strict JSON: missing/nonfinite measurements stay missing, never become zero."""
    if isinstance(value, dict):
        return {str(k): portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def export_report(path, run):
    report = json.loads(path.read_text())
    if report.get("schema") != "velocity_exploration_v1_evaluation" or not report.get("passed"):
        return None
    if report.get("worlds") != 1 or not report.get("single_mission"):
        raise ValueError(f"single-world, single-mission report required: {path}")
    rows, coverage, _, _, episode = recorded_episode(report, 0)
    objects, geometry = load_geometry(report, path)
    trajectory_fields = {
        "t": "time_s", "p": "positions", "v": "body_velocity_local_mps",
        "velocity": "velocity_local_mps", "ref": "reference_position_local",
        "ref_yaw": "reference_yaw_rad", "valid": "reference_is_viewpoint",
        "gain": "reference_expected_gain", "generation": "reference_generation",
        "clearance": "obstacle_clearance_m", "yaw_rate": "measured_yaw_rate_rps",
        "region": "active_region", "kind": "reference_kind",
        "realized": "reference_realized_gain", "global_ref": "reference_global_destination",
        "geofence_margin": "horizontal_geofence_margin_m",
        "dest_age": "reference_destination_age_s", "dest_stagnation": "reference_destination_stagnation_s",
        "dest_route": "reference_destination_route_m", "dest_retired": "reference_destination_retired",
        "dest_reason": "reference_destination_retire_reason",
        "cleanup_active": "cleanup_task_active", "cleanup_id": "cleanup_task_id",
        "cleanup_bounds": "cleanup_task_bounds", "cleanup_phase": "cleanup_task_phase",
        "cleanup_age": "cleanup_task_age_s", "cleanup_stagnation": "cleanup_task_stagnation_s",
        "cleanup_route": "cleanup_task_remaining_route_m", "cleanup_patches": "cleanup_patch_count",
    }
    trajectory = []
    for row in rows:
        point = {short: row[source] if short == "t" else row.get(source, [None])[0]
                 for short, source in trajectory_fields.items()}
        trajectory.append(point)
    coverage_rows = []
    for row in coverage:
        coverage_rows.append(dict(
            t=row["time_s"], volume=row["whole_map_coverage"][0],
            regions=row["region_coverage"][0],
            horizontal=row.get("horizontal_whole_map_coverage", [None])[0],
            height=row.get("coverage_by_height", [None])[0],
            observed_m3=row.get("observed_free_volume_m3", [None])[0],
        ))
    snapshots = []
    maps = path.with_suffix(".maps.npz")
    origin, resolution, shape = [-75., -75., 0.], .5, None
    if maps.exists():
        with np.load(maps, allow_pickle=False) as archive:
            origin = archive["origin_xyz_m"].tolist()
            resolution = float(archive["resolution_m"])
            for meta in report["coverage_diagnostics"].get("snapshot_metadata", []):
                if meta["world"] != 0 or meta["episode_id"] != episode:
                    continue
                key = meta["key"] + "_observed_state_3d"
                if key not in archive:
                    continue
                state = archive[key]
                shape = list(state.shape)
                # Only actual observed state. Never export explorable ground truth
                # as a sensor map; that archive array is a coverage denominator.
                snapshots.append(dict(t=meta["time_s"], free=bits(state == 0),
                                      occupied=bits(state == 1), terminal=meta["terminal"]))
    media_dir = run / "media" / path.parent.name / path.stem
    links = {"report": "../" + path.relative_to(run).as_posix()}
    for name in ["trajectory.png", "trajectory_3d.png", "replay.mp4"]:
        candidate = media_dir / name
        if candidate.exists():
            links[name] = "../" + candidate.relative_to(run).as_posix()
    fused = media_dir.parent / "fused_maps/index.html"
    if fused.exists():
        links["fused"] = "../" + fused.relative_to(run).as_posix()
    if maps.exists():
        links["maps"] = "../" + maps.relative_to(run).as_posix()
    return portable(dict(
        reference_source=report.get('reference_source', 'rule_reference'),
        actor_architecture=report.get('actor_architecture', 'velocity_exploration_v1'),
        update=int(report["checkpoint_update"]), seed=int(report["layout_seed"]),
        limit_seconds=report.get("episode_seconds"),
        transitions=report.get("checkpoint_agent_transitions"), agents=report["agents_per_world"],
        mission=report["mission"], trajectory=trajectory, coverage=coverage_rows,
        collisions=report.get("collision_events", []), per_agent=report.get("per_agent_metrics", {}).get("agents", []),
        objects=objects, geometry=geometry, origin=origin, resolution=resolution, shape=shape,
        snapshots=snapshots, links=links, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    reports = []
    for path in sorted((run / "evaluations").glob("update_*/map_*.json")):
        report = export_report(path, run)
        if report:
            reports.append(report)
    if not reports:
        raise ValueError("no completed real evaluations found")
    overview = []
    for filename, title in [
        ("evaluation.png", "完整三图评估趋势"),
        ("training.png", "训练奖励、熵和损失"),
        ("reward_breakdown.png", "奖励分项（实际应用尺度）"),
    ]:
        path = run / "figures" / filename
        if path.is_file():
            overview.append(dict(title=title, url="../figures/" + filename))
    best_path = run / "best_checkpoint.json"
    best_update = json.loads(best_path.read_text()).get("global_update") if best_path.is_file() else None
    progress_path = run / 'progress.json'
    training_status = None
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text())
        error = progress.get('error', '') or ''
        summary = ('Isaac评估进程崩溃（退出码 -11），检查点已保存。'
                   if 'exit code -11' in error else
                   '任务异常中止，请查看运行日志。' if progress.get('status') == 'failed' else '')
        training_status = dict(status=progress.get('status'),
            update=progress.get('latest_global_update'), target=progress.get('target_additional_updates'),
            transitions=progress.get('latest_agent_transitions'), phase=progress.get('phase'),
            summary=summary, latest_evaluated_update=max(r['update'] for r in reports))
    data = dict(schema="recorded_velocity_evaluation_viewer_v1", run=run.name,
                generated_at=datetime.now(timezone.utc).isoformat(), expected_maps=3, reports=reports,
                overview=overview, best_update=best_update, training_status=training_status)
    data = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).parent / "assets/velocity_evaluation_viewer.html"
    html = template.read_text().replace("/*__EVALUATION_DATA__*/null", data)
    output = run / "evaluation_web/index.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, suffix=".html", delete=False) as stream:
        stream.write(html)
        temporary = Path(stream.name)
    temporary.replace(output)
    print(json.dumps(dict(output=str(output), completed_reports=len(reports),
                          updates=sorted({r["update"] for r in reports}), bytes=output.stat().st_size), ensure_ascii=False))


if __name__ == "__main__":
    main()
