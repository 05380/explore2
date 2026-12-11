"""Pre-reset training telemetry; observational only, never a policy input."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .velocity_coverage_diagnostics import VelocityCoverageDiagnostics


def log_coverage_milestones(output, info, step, policy_hz):
    """Write only actual first-crossing events, before any selective world reset."""
    if 'coverage_milestones_first_reached' not in info:
        return
    import torch
    for world, index in torch.nonzero(info['coverage_milestones_first_reached'], as_tuple=False).tolist():
        threshold = float(info['coverage_milestone_thresholds'][index])
        key = f'coverage_milestone_{100*threshold:g}'
        event = dict(world=world, episode_id=int(info['episode_ids'][world]), step=step,
            duration_s=int(info['episode_steps'][world])/policy_hz,
            coverage_threshold=threshold, whole_map_coverage=float(info['whole_map_coverage'][world]),
            raw_reward_per_agent=info['reward_components'][key][world].detach().cpu().tolist())
        VelocityTrainingDiagnostics._append(Path(output)/'training_milestones.jsonl', event)


class VelocityTrainingDiagnostics(VelocityCoverageDiagnostics):
    def __init__(self, output, worlds, agents, policy_hz, *, snapshot_steps=(), dimensions=(.4,.5,.25), volume_reference=None):
        super().__init__(worlds, agents, policy_hz, snapshot_steps=snapshot_steps, sample_seconds=2., volume_reference=volume_reference)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.motion_path = self.output / "training_motion.jsonl"
        self.event_path = self.output / "training_events.jsonl"
        if self.motion_path.exists() or self.event_path.exists():
            raise ValueError("training diagnostic output already exists")
        self.horizontal_diameter = math.hypot(*dimensions[:2])
        self.event_count = 0

    @staticmethod
    def _append(path, record):
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def __call__(self, mapper, info):
        count = len(self.samples)
        ends_before = len(self.episode_ends)
        super().__call__(mapper, info)
        log_coverage_milestones(self.output, info, self.step, self.policy_hz)
        if len(self.samples) > count:
            motion = {k: self.samples[-1][k] for k in ("step", "time_s", "episode_ids", "episode_steps")}
            for key in ("position_local", "velocity_local", "body_velocity_local_mps", "home_coverage",
                        "command_body_velocity_mps", "command_yaw_rate_rps", "measured_yaw_rate_rps",
                        "obstacle_clearance_m", "nearest_peer_center_distance_m", "minimum_depth_m",
                        "active_region", "supporting", "terminated", "truncated"):
                motion[key] = self._list(info[key])
            for key in ('applied_world_velocity_mps', 'horizontal_geofence_margin_m',
                        'lidar_frame_fresh','lidar_frame_age_s','lidar_valid_bin_fraction',
                        'lidar_has_valid_return','lidar_minimum_valid_range_m','lidar_visibility_score',
                        'student_goal_age_s','student_goal_check_due','student_goal_selected',
                        'dynamic_detection_count','dynamic_track_count','static_endpoint_withheld_fraction',
                        'dynamic_surface_gap_m','dynamic_collision'):
                if key in info:
                    motion[key] = self._list(info[key])
            self._append(self.motion_path, motion)
        for source in self.episode_ends[ends_before:]:
            world = source["world"]
            collided = info["collision"][world]
            near_obstacle = bool((collided & (info["obstacle_clearance_m"][world] <= .15)).any())
            near_peer = bool((collided & (info["nearest_peer_center_distance_m"][world]
                                         - self.horizontal_diameter <= .15)).any())
            event = dict(source)
            event.update(obstacle_contact_proximity=near_obstacle, peer_contact_proximity=near_peer,
                         contact_classification="proximity heuristic; inspect raw forces and clearances")
            for key in ("position_local", "velocity_local", "collision", "max_contact_force_n",
                        "obstacle_clearance_m", "nearest_peer_center_distance_m", "minimum_depth_m",
                        "command_body_velocity_mps", "command_yaw_rate_rps"):
                event[key] = self._list(info[key][world])
            self._append(self.event_path, event)
            self.event_count += 1

    def write(self):
        if not self.samples:
            return None
        report = self.report(self.output / "training_coverage.maps.npz")
        report.update(motion_jsonl=str(self.motion_path.resolve()), events_jsonl=str(self.event_path.resolve()),
                      event_count=self.event_count, context="stochastic training rollouts; not frozen-policy evaluation")
        path = self.output / "training_coverage.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, allow_nan=False) + "\n")
        temporary.replace(path)
        return path


class VelocityStreamingDiagnostics:
    """Bounded-memory long-run telemetry; maps are retained by evaluation only.

    All world endings stream to disk. Motion samples use at most three worlds,
    every five seconds. No per-episode map arrays or growing Python lists.
    """
    def __init__(self, output, worlds, agents, policy_hz, *, dimensions=(.4,.5,.25)):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.motion_path = self.output / 'training_motion.jsonl'
        self.event_path = self.output / 'training_events.jsonl'
        if self.motion_path.exists() or self.event_path.exists():
            raise ValueError('training diagnostic output already exists')
        self.worlds, self.agents, self.step = worlds, agents, 0
        self.sample_steps = max(1, round(5 * policy_hz))
        self.policy_hz = policy_hz
        self.horizontal_diameter = math.hypot(*dimensions[:2])
        self.event_count = 0

    def __call__(self, mapper, info):
        import torch
        self.step += 1
        log_coverage_milestones(self.output, info, self.step, self.policy_hz)
        if self.step == 1 or self.step % self.sample_steps == 0:
            fields = ('position_local', 'body_velocity_local_mps', 'command_body_velocity_mps',
                      'command_yaw_rate_rps', 'home_coverage', 'episode_ids', 'episode_steps')
            row = dict(step=self.step, sampled_worlds=list(range(min(3, self.worlds))))
            row.update({key: info[key][:3].detach().cpu().tolist() for key in fields})
            for key in ('lidar_frame_fresh','lidar_frame_age_s','lidar_valid_bin_fraction',
                        'dynamic_detection_count','dynamic_track_count','static_endpoint_withheld_fraction',
                        'dynamic_surface_gap_m','dynamic_collision',
                        'lidar_has_valid_return','lidar_minimum_valid_range_m','lidar_visibility_score',
                        'student_goal_age_s','student_goal_check_due','student_goal_selected',
                        'reference_position_local','reference_yaw_rad','reference_is_viewpoint',
                        'reference_expected_gain','reference_generation','reference_switched',
                        'reference_kind','reference_realized_gain','reference_global_destination',
                        'reference_failed_assignments','reference_transfer_assignments',
                        'reference_destination_age_s','reference_destination_stagnation_s',
                        'reference_destination_route_m','reference_destination_retired',
                        'reference_destination_retire_reason','reference_destination_failures',
                        'cleanup_task_active','cleanup_task_id','cleanup_task_bounds','cleanup_task_phase',
                        'cleanup_task_age_s','cleanup_task_stagnation_s','cleanup_task_remaining_route_m',
                        'cleanup_patch_count','cleanup_task_retired','cleanup_task_finish_reason'):
                if key in info:row[key]=info[key][:3].detach().cpu().tolist()
            VelocityTrainingDiagnostics._append(self.motion_path, row)
        for world in torch.nonzero(info['terminated'] | info['truncated'], as_tuple=True)[0].tolist():
            collided = info['collision'][world]
            collision = bool(collided.any())
            bounds = bool(info['out_of_bounds'][world].any())
            completed = bool(info['team_completed'][world]) and not collision and not bounds
            whole = (float(info['whole_map_coverage'][world]) if 'whole_map_coverage' in info else
                     float((mapper.state[world] != -1).any(0).float().mean()))
            event = dict(world=world, episode_id=int(info['episode_ids'][world]), step=self.step,
                         duration_s=int(info['episode_steps'][world]) / self.policy_hz,
                         reason='collision' if collision else 'out_of_bounds' if bounds else
                         'completed' if completed else 'timeout',
                         final_whole_map_coverage=whole,
                         final_home_coverage=info['home_coverage'][world].detach().cpu().tolist(),
                         static_contact_proximity=bool((collided & (info['obstacle_clearance_m'][world] <= .15)).any()),
                         peer_contact_proximity=bool((collided & (info['nearest_peer_center_distance_m'][world]
                                                               - self.horizontal_diameter <= .15)).any()))
            for key in ('position_local', 'collision', 'max_contact_force_n', 'minimum_depth_m',
                        'obstacle_clearance_m', 'nearest_peer_center_distance_m'):
                event[key] = info[key][world].detach().cpu().tolist()
            VelocityTrainingDiagnostics._append(self.event_path, event)
            self.event_count += 1

    def write(self):
        path = self.output / 'streaming_diagnostics.json'
        path.write_text(json.dumps(dict(steps=self.step, event_count=self.event_count,
            motion_jsonl=str(self.motion_path), events_jsonl=str(self.event_path),
            sampled_worlds=list(range(min(3, self.worlds))), motion_interval_seconds=5.,
            context='stochastic training; evaluate frozen policy separately'), indent=2) + '\n')
        return path
