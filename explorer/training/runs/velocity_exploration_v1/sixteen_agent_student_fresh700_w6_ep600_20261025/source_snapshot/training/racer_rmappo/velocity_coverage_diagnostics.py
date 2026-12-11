"""Observed-map coverage evidence captured before an Isaac world resets."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def evaluation_episode_steps(policy_hz, training_steps, seconds=None):
    """Change the environment deadline without changing the policy clock."""
    if seconds is None:
        return int(training_steps)
    count = float(seconds) * float(policy_hz)
    if not math.isfinite(count) or count < 1 or not math.isclose(count, round(count)):
        raise ValueError("episode seconds must give a positive integer number of policy steps")
    return int(round(count))


def validate_evaluation_flight_model(checkpoint, runtime_contract, *, legacy_hummingbird=False):
    saved = checkpoint.get("flight_model_contract")
    if saved is not None:
        if saved != runtime_contract:
            raise ValueError("checkpoint/runtime flight model differs")
        return "checkpoint_contract_matched"
    controller = runtime_contract.get("controller", {}).get("version", "lee_position_v1")
    if not (legacy_hummingbird
            and runtime_contract["model"].lower() == "hummingbird"
            and controller == "lee_position_v1"):
        raise ValueError(
            "legacy checkpoint has no flight-model contract; reproduce explicitly "
            "with --legacy-hummingbird, or use a checkpoint matching the current dynamics"
        )
    return "explicit_legacy_hummingbird_assumption_requires_baseline_reproduction"


def horizontal_region_coverage(columns, region_xy, num_regions):
    """Return region fractions and exact area-weighted whole-map fractions."""
    columns = torch.as_tensor(columns, dtype=torch.bool)
    ids = region_xy.to(device=columns.device, dtype=torch.long).reshape(-1)
    if columns.ndim != 3 or columns.shape[-2:] != region_xy.shape:
        raise ValueError("expected [world,y,x] columns and [y,x] region ids")
    totals = torch.bincount(ids, minlength=num_regions).clamp_min(1)
    counts = torch.zeros(columns.shape[0], num_regions, device=columns.device)
    counts.scatter_add_(1, ids[None].expand(columns.shape[0], -1), columns.flatten(1).float())
    return counts / totals, columns.float().mean(dim=(-2, -1))


def first_episode_summary(report):
    """Score each world's first episode, preserving completed maps before reset."""
    diagnostic = report['coverage_diagnostics']
    final = diagnostic['final_measurement']
    records = []
    for world in range(report['worlds']):
        events = [event for event in diagnostic['episode_ends']
                  if event['world'] == world and event['episode_id'] == 0]
        if events:
            event = min(events, key=lambda item: item['global_step'])
            records.append(dict(world=world, reason=event['reason'], duration_s=event['duration_s'],
                whole_map_coverage=event['final_whole_map_coverage'],
                weakest_home_coverage=min(event['final_home_coverage'])))
        else:
            if final['episode_ids'][world] != 0:
                raise ValueError('first-episode terminal evidence missing before reset')
            records.append(dict(world=world, reason='evaluation_deadline', duration_s=report['steps']/10.,
                whole_map_coverage=final['whole_map_coverage'][world],
                weakest_home_coverage=min(final['region_coverage'][world])))
    return dict(worlds=records,
        mean_whole_map_coverage=float(np.mean([row['whole_map_coverage'] for row in records])),
        mean_weakest_home_coverage=float(np.mean([row['weakest_home_coverage'] for row in records])),
        successful_first_episodes=sum(row['reason'] == 'completed' for row in records),
        collision_first_episodes=sum(row['reason'] == 'collision' for row in records),
        definition='Each world contributes its first episode terminal map, including success/collision; '
                   'a successful reset never replaces that score with a new low-coverage map.')


class VelocityCoverageDiagnostics:
    """Measurement only: no policy, reward, scheduling or map mutations."""

    def __init__(self, worlds, agents, policy_hz, snapshot_steps=(), sample_seconds=1.0,
                 volume_reference=None, save_observed_state=False):
        self.worlds, self.agents = int(worlds), int(agents)
        self.policy_hz = float(policy_hz)
        self.sample_steps = evaluation_episode_steps(policy_hz, 1, sample_seconds)
        self.snapshot_steps = set(int(s) for s in snapshot_steps)
        self.step = 0
        self.samples, self.episode_ends, self.snapshot_metadata = [], [], []
        self.map_arrays = {}
        self.volume_reference = volume_reference
        self.save_observed_state = bool(save_observed_state)
        self._pending_columns = self._pending_voxels = self._peak_home = None
        self._rvo_minimum = None
        self._rvo_minimum_sum = None
        self._last_sample_step = 0

    @staticmethod
    def _list(tensor):
        return tensor.detach().cpu().tolist()

    def __call__(self, mapper, info):
        self.step += 1
        home = info["home_coverage"]
        if self._peak_home is None:
            self._peak_home = torch.zeros_like(home)
            self._pending_columns = torch.zeros_like(info["team_unique_new_columns"])
            self._pending_voxels = torch.zeros_like(info["team_unique_new_voxels"])
            self._rvo_minimum = home.new_tensor(float("inf"))
            self._rvo_minimum_sum = home.new_tensor(0.)
        self._peak_home = torch.maximum(self._peak_home, home)
        self._pending_columns += info["team_unique_new_columns"]
        self._pending_voxels += info["team_unique_new_voxels"]
        minimum = info["rvo_predicted_peer_clearance_m"].amin()
        self._rvo_minimum = torch.minimum(self._rvo_minimum, minimum)
        self._rvo_minimum_sum += minimum
        done = info["terminated"] | info["truncated"]
        done_ids = torch.nonzero(done, as_tuple=True)[0].tolist()
        sample = self.step == 1 or self.step % self.sample_steps == 0 or bool(done_ids)
        snapshot = self.step in self.snapshot_steps
        if not (sample or snapshot):
            return

        columns = (mapper.state != -1).any(dim=1)
        region_coverage, whole_coverage = horizontal_region_coverage(
            columns, mapper.region_ids[0], mapper.num_regions
        )
        ever_coverage, whole_ever = horizontal_region_coverage(
            mapper.seen_columns, mapper.region_ids[0], mapper.num_regions
        )
        frontier_xy = mapper.frontier_mask().any(dim=1)
        frontier_fraction, _ = horizontal_region_coverage(
            frontier_xy, mapper.region_ids[0], mapper.num_regions
        )
        region_sizes = torch.bincount(
            mapper.region_ids[0].long().flatten(), minlength=mapper.num_regions
        )
        record = {
            "step": self.step, "time_s": self.step / self.policy_hz,
            "interval_seconds": (self.step - self._last_sample_step) / self.policy_hz,
            "episode_ids": self._list(info["episode_ids"]),
            "episode_steps": self._list(info["episode_steps"]),
            "region_coverage": self._list(region_coverage),
            "whole_map_coverage": self._list(whole_coverage),
            "ever_seen_region_coverage": self._list(ever_coverage),
            "ever_seen_whole_map_coverage": self._list(whole_ever),
            "frontier_columns_by_region": self._list(
                (frontier_fraction * region_sizes).round().long()
            ),
            "active_region": self._list(info["active_region"]),
            "supporting": self._list(info["supporting"]),
            "new_columns_since_previous_sample": self._list(self._pending_columns),
            "new_voxels_since_previous_sample": self._list(self._pending_voxels),
            "done": self._list(done),
        }
        if self.volume_reference is not None:
            volume = info['volume_metrics']
            record.update(horizontal_whole_map_coverage=record['whole_map_coverage'],
                          horizontal_region_coverage=record['region_coverage'],
                          whole_map_coverage=self._list(volume['coverage']),
                          region_coverage=self._list(volume['region_coverage']),
                          observed_free_volume_m3=self._list(volume['observed_free_volume_m3']),
                          explorable_volume_m3=self._list(volume['explorable_volume_m3']),
                          coverage_by_height=self._list(volume['coverage_by_height']),
                          false_free_fraction=self._list(volume['false_free_fraction']))
            region_coverage, whole_coverage = volume['region_coverage'], volume['coverage']
        self.samples.append(record)
        self._pending_columns.zero_()
        self._pending_voxels.zero_()
        self._last_sample_step = self.step
        for world in done_ids:
            reason = ("collision" if bool(info["collision"][world].any()) else
                      "out_of_bounds" if bool(info["out_of_bounds"][world].any()) else
                      "completed" if bool(info["team_completed"][world]) else "timeout")
            self.episode_ends.append({
                "world": world, "episode_id": int(info["episode_ids"][world]),
                "global_step": self.step,
                "duration_s": int(info["episode_steps"][world]) / self.policy_hz,
                "reason": reason,
                "final_home_coverage": self._list(home[world]),
                "peak_home_coverage": self._list(self._peak_home[world]),
                "final_whole_map_coverage": float(whole_coverage[world]),
            })
        snapshot_worlds = range(self.worlds) if snapshot else done_ids
        for world in snapshot_worlds:
            key = f"step{self.step:06d}_world{world:03d}"
            for field, tensor in (("known", columns), ("ever_seen", mapper.seen_columns),
                                  ("frontier", frontier_xy)):
                self.map_arrays[f"{key}_{field}"] = tensor[world].detach().cpu().numpy().copy()
            self.snapshot_metadata.append({
                "key": key, "step": self.step, "time_s": self.step / self.policy_hz,
                "world": world, "episode_id": int(info["episode_ids"][world]),
                "terminal": world in done_ids,
            })
            if self.save_observed_state:
                self.map_arrays[f'{key}_observed_state_3d'] = (
                    mapper.state[world].detach().cpu().numpy().astype(np.int8, copy=True)
                )
            if self.volume_reference is not None:
                self.map_arrays[f'{key}_mapped_free_3d'] = (mapper.state[world] == 0).cpu().numpy().copy()
                self.map_arrays[f'world{world:03d}_explorable_free_3d'] = self.volume_reference.mask[world].cpu().numpy().copy()
        if "region_ids" not in self.map_arrays:
            self.map_arrays["region_ids"] = mapper.region_ids[0].detach().cpu().numpy().copy()
            self.map_arrays["origin_xyz_m"] = mapper.origin_xyz.detach().cpu().numpy().copy()
            self.map_arrays["resolution_m"] = np.array(mapper.resolution)
        self._peak_home[done] = 0.

    def report(self, map_output: Path):
        if not self.samples:
            raise ValueError("no coverage measurements recorded")
        np.savez_compressed(map_output, **self.map_arrays)
        report = {
            "schema": "velocity_coverage_diagnostics_v1",
            "definitions": {
                "whole_map_coverage": "Area-weighted known horizontal columns / all map columns.",
                "ever_seen": "First classified observation within each episode; does not double count UNKNOWN reclassification.",
                "frontier_columns_by_region": "Observed free adjacent to unknown, projected to XY; NOT a reachability certificate.",
                "snapshot": "Observed arrays captured before automatic reset; explorable_free_3d is a separately named evaluation reference, not a sensor observation.",
                "observed_state_3d": "Optional actual fused voxel states: -1 UNKNOWN, 0 FREE, 1 OCCUPIED; never reconstructed from scene truth.",
            },
            "final_measurement": self.samples[-1],
            "samples": self.samples, "episode_ends": self.episode_ends,
            "snapshot_metadata": self.snapshot_metadata,
            "map_snapshots": str(map_output.resolve()),
            "full_observed_state_saved": self.save_observed_state,
            "minimum_rvo_peer_clearance_m": float(self._rvo_minimum),
            "time_mean_minimum_rvo_peer_clearance_m": float(self._rvo_minimum_sum / self.step),
        }
        if self.volume_reference is not None:
            report.update(schema='velocity_coverage_diagnostics_v2', coverage_metric='explorable_free_volume_v1',
                          volume_reference=self.volume_reference.report())
            report['definitions']['whole_map_coverage'] = 'Correctly mapped FREE / launch-connected reference free volume; horizontal coverage is auxiliary.'
        return report


def compare_duration_reports(short, long):
    """Verify a common trajectory prefix before interpreting extra flight time."""
    for key in ("checkpoint", "checkpoint_update", "seed", "layout_seed", "worlds",
                "agents_per_world", "flight_model_contract", "policy_clock_training_steps"):
        if short[key] != long[key]:
            raise ValueError(f"duration evaluation {key} differs")
    if not (short["passed"] and long["passed"] and short["deterministic"] and long["deterministic"]):
        raise ValueError("paired duration evaluation requires passed deterministic runs")
    short_trajectory = {s["step"]: s for s in short["trajectory_samples"]}
    long_trajectory = {s["step"]: s for s in long["trajectory_samples"]}
    common = sorted(short_trajectory.keys() & long_trajectory.keys())
    if not common:
        raise ValueError("no common trajectory prefix")
    position_error = max(float(np.abs(np.asarray(short_trajectory[s]["positions"])
                                     - np.asarray(long_trajectory[s]["positions"])).max()) for s in common)
    action_error = max(float(np.abs(np.asarray(short_trajectory[s]["actions"])
                                   - np.asarray(long_trajectory[s]["actions"])).max()) for s in common)
    short_samples = {s["step"]: s for s in short["coverage_diagnostics"]["samples"]}
    long_samples = {s["step"]: s for s in long["coverage_diagnostics"]["samples"]}
    short_end = short_samples[short["steps"]]
    long_prefix_end = long_samples[short["steps"]]
    long_end = long_samples[long["steps"]]
    coverage_error = max(float(np.abs(np.asarray(short_samples[s]["region_coverage"])
                                     - np.asarray(long_samples[s]["region_coverage"])).max())
                         for s in short_samples.keys() & long_samples.keys())
    first_end_step = {}
    for event in long["coverage_diagnostics"]["episode_ends"]:
        first_end_step.setdefault(event["world"], event["global_step"])
    continuous = [w for w in range(long["worlds"])
                  if first_end_step.get(w, long["steps"]) >= long["steps"]]
    at_short = np.asarray(long_prefix_end["whole_map_coverage"])
    at_long = np.asarray(long_end["whole_map_coverage"])
    def gains_after_boundary():
        result = np.zeros(long["worlds"])
        for sample in long_samples.values():
            if sample["step"] > short["steps"]:
                result += np.asarray(sample["new_columns_since_previous_sample"])
        return result.tolist()
    return {
        "prefix_passed": position_error <= 1e-3 and action_error <= 1e-5 and coverage_error <= 1e-6,
        "prefix_position_max_error_m": position_error,
        "prefix_action_max_error": action_error,
        "prefix_region_coverage_max_error": coverage_error,
        "common_trajectory_samples": len(common),
        "short_end_whole_map_coverage": short_end["whole_map_coverage"],
        "long_at_short_time_whole_map_coverage": at_short.tolist(),
        "long_end_whole_map_coverage": at_long.tolist(),
        "continuous_first_episode_worlds": continuous,
        "continuous_world_coverage_gain_mean": (
            float((at_long[continuous] - at_short[continuous]).mean()) if continuous else None
        ),
        "extra_time_unique_columns_per_world": gains_after_boundary(),
        "late_episode_ends": [e for e in long["coverage_diagnostics"]["episode_ends"]
                              if e["global_step"] > short["steps"]],
        "interpretation": "Use coverage gains only after the common-prefix check passes. "
                          "Continuous-world gains exclude resets before the extended deadline.",
    }
