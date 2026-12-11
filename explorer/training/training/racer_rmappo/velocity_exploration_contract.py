"""Versioned contract for velocity-based cooperative exploration.

This contract deliberately lives beside the historical candidate and fixed-goal
policies.  It does not reinterpret their checkpoints or silently change their
observation spaces.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import yaml
from .velocity_reference import reference_mode


VERSION = "velocity_exploration_v1"


def policy_clock_steps(timing: Mapping[str, Any]) -> int:
    """Keep a learned time feature independent of the world's reset deadline."""
    value = float(timing.get('policy_clock_steps', timing['episode_steps']))
    if not math.isfinite(value) or value < 1 or value != round(value):
        raise ValueError('policy_clock_steps must be a positive integer')
    return int(value)


def require_policy_clock_compatibility(saved_config, runtime_config):
    from .mid360_contract import require_sensor_compatibility
    require_sensor_compatibility(saved_config, runtime_config)
    from .velocity_timing import require_rate_compatibility
    require_rate_compatibility(saved_config, runtime_config)
    if policy_clock_steps(saved_config['timing']) != policy_clock_steps(runtime_config['timing']):
        raise ValueError('checkpoint/runtime policy clock differs; preserve timing.policy_clock_steps when extending episodes')


def _positive(mapping: Mapping[str, Any], key: str) -> float:
    value = float(mapping[key])
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be positive and finite")
    return value


def per_step_discount(per_second: float, control_hz: float) -> float:
    """Convert a physical-time discount into a fixed-rate step discount."""
    if not (0.0 < float(per_second) <= 1.0):
        raise ValueError("per-second discount must be in (0, 1]")
    if not math.isfinite(float(control_hz)) or float(control_hz) <= 0.0:
        raise ValueError("control_hz must be positive and finite")
    return float(per_second) ** (1.0 / float(control_hz))


def resize_pinhole_intrinsics(camera: Mapping[str, Any], width: int, height: int) -> dict[str, Any]:
    """Return resized intrinsics with the zero-based pixel-center convention."""
    source_width, source_height = int(camera["width"]), int(camera["height"])
    if min(source_width, source_height, int(width), int(height)) < 1:
        raise ValueError("camera resolutions must be positive")
    scale_x, scale_y = int(width) / source_width, int(height) / source_height
    result = dict(camera)
    result["fx"] = float(camera["fx"]) * scale_x
    result["fy"] = float(camera["fy"]) * scale_y
    result["cx"] = (float(camera["cx"]) + 0.5) * scale_x - 0.5
    result["cy"] = (float(camera["cy"]) + 0.5) * scale_y - 0.5
    result["width"], result["height"] = int(width), int(height)
    return result


def validate_velocity_exploration_config(cfg: Mapping[str, Any]) -> None:
    from .mid360_contract import uses_mid360, validate_mid360
    lidar = uses_mid360(cfg)
    required = {
        "schema_version",
        "policy",
        "scenario",
        "parallelism",
        "timing",
        "vehicle",
        "observation",
        "mapping",
        "network",
        "reward",
        "ppo",
        "training",
        "reset",
    }
    required.add('perception' if lidar else 'camera')
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"missing velocity exploration sections: {missing}")
    if cfg["policy"].get("version") != VERSION:
        raise ValueError(f"policy.version must be {VERSION}")
    if bool(cfg["training"].get("curriculum_enabled", True)):
        raise ValueError("the direct full-scene experiment requires curriculum_enabled=false")

    scenario = cfg["scenario"]
    if [float(v) for v in scenario["size_m"]] != [150.0, 150.0, 5.0]:
        raise ValueError("full-scene contract requires a 150 x 150 x 5 m world")
    agents = int(scenario["agents_per_world"])
    if agents < 2 or agents > 16:
        raise ValueError("agents_per_world must be between 2 and 16")
    heading = scenario.get('spawn_heading', 'zero')
    if heading not in ('zero', 'responsibility_outward'):
        raise ValueError('unknown spawn heading mode')
    if heading == 'responsibility_outward' and cfg['mapping'].get('responsibility_layout') != 'radial_sectors':
        raise ValueError('outward spawn headings require radial responsibility sectors')
    if int(scenario["buildings"]) != 12:
        raise ValueError("the user-confirmed final scene contains 12 buildings")
    if bool(scenario.get("randomize_layout_each_reset", True)):
        raise ValueError("static GPU meshes may only reshuffle at a process boundary")
    if scenario.get("layout_randomization") != "full_complexity_static_pool_per_process":
        raise ValueError("full-scene direct training requires a full-complexity static layout pool")
    if int(scenario.get("reshuffle_after_min_world_episodes", 0)) < 1:
        raise ValueError("layout reshuffle interval must be positive")
    for key in ("trees", "walls"):
        if int(scenario[key]) < 0:
            raise ValueError(f"scenario.{key} must be non-negative")

    parallel = cfg["parallelism"]
    initial_worlds = int(parallel["initial_worlds"])
    candidates = [int(value) for value in parallel["benchmark_world_counts"]]
    if initial_worlds < 1 or initial_worlds not in candidates:
        raise ValueError("initial_worlds must be one of benchmark_world_counts")
    if candidates != sorted(set(candidates)):
        raise ValueError("benchmark_world_counts must be strictly increasing and unique")
    if str(parallel["reset_mode"]) != "independent_world":
        raise ValueError("parallel worlds must use independent_world reset")

    timing = cfg["timing"]
    policy_hz = _positive(timing, "policy_hz")
    physics_hz = _positive(timing, "physics_hz")
    scheduler_hz = _positive(timing, "scheduler_hz")
    fusion_hz = _positive(timing, "map_fusion_hz")
    if not math.isclose(physics_hz / policy_hz, round(physics_hz / policy_hz)):
        raise ValueError("physics_hz must be an integer multiple of policy_hz")
    if not math.isclose(policy_hz / scheduler_hz, round(policy_hz / scheduler_hz)):
        raise ValueError("policy_hz must be an integer multiple of scheduler_hz")
    if not math.isclose(policy_hz / fusion_hz, round(policy_hz / fusion_hz)):
        raise ValueError("policy_hz must be an integer multiple of map_fusion_hz")
    episode_seconds = _positive(timing, "episode_seconds")
    expected_episode_steps = int(round(episode_seconds * policy_hz))
    if int(timing["episode_steps"]) != expected_episode_steps:
        raise ValueError("episode_steps must equal episode_seconds * policy_hz")
    policy_clock_steps(timing)
    if cfg.get('completion', {}).get('mode') == 'bounded_cleanup':
        if float(cfg['mapping'].get('team_completion_coverage', 0)) not in (.9,.95):
            raise ValueError('bounded cleanup requires an explicit 90% or 95% team target')
        for key in ('cleanup_seconds', 'stagnation_seconds', 'progress_fraction'):
            _positive(cfg['completion'], key)
        if float(cfg['completion']['cleanup_seconds']) > episode_seconds:
            raise ValueError('cleanup cannot exceed the whole mission deadline')
        if type(cfg['completion'].get('task_aware',False)) is not bool:
            raise ValueError('completion.task_aware must be boolean')
        if cfg['completion'].get('task_aware',False):
            task_limit=_positive(cfg['completion'],'task_cleanup_seconds')
            if not float(cfg['completion']['cleanup_seconds'])<=task_limit<=episode_seconds:
                raise ValueError('task cleanup must cover ordinary cleanup and fit within episode')
    elif cfg.get('completion', {}).get('mode', 'immediate') != 'immediate':
        raise ValueError('unknown coverage completion mode')

    vehicle = cfg["vehicle"]
    dimensions = [float(value) for value in vehicle["dimensions_m"]]
    if dimensions != ([0.485, 0.433, 0.263] if lidar else [0.4, 0.5, 0.25]):
        raise ValueError("vehicle dimensions differ from the confirmed airframe")
    for key in (
        "cruise_speed_mps",
        "max_speed_mps",
        "max_reverse_speed_mps",
        "max_lateral_speed_mps",
        "max_vertical_speed_mps",
        "max_acceleration_mps2",
        "max_yaw_rate_rps",
        "obstacle_surface_clearance_m",
        "inter_drone_surface_clearance_m",
    ):
        _positive(vehicle, key)
    if float(vehicle["cruise_speed_mps"]) > float(vehicle["max_speed_mps"]):
        raise ValueError("cruise speed cannot exceed maximum speed")
    if max(float(vehicle["max_reverse_speed_mps"]), float(vehicle["max_lateral_speed_mps"])) > float(vehicle["max_speed_mps"]):
        raise ValueError("blind-direction speed limits cannot exceed maximum speed")
    if str(vehicle["inter_drone_distance_reference"]) != "surface_to_surface":
        raise ValueError("inter-drone clearance must use the surface-to-surface reference")

    validate_mid360(cfg)
    if not lidar:
        camera = cfg["camera"]
        if not bool(camera["fixed_to_body"]):
            raise ValueError("the current D455M is fixed to the body")
        if float(camera["min_depth_m"]) != 0.2 or float(camera["max_depth_m"]) != 10.0:
            raise ValueError("camera range must match the confirmed 0.2-10 m setting")
        if [int(v) for v in camera["sensor_native_resolution"]] != [640, 360]:
            raise ValueError("the D455M native-resolution declaration changed")
        if camera.get("training_backend") != "warp_static_mesh" or camera.get("evaluation_backend") != "isaac_rtx":
            raise ValueError("training/evaluation depth backends violate the parity contract")
        render_resolution = [int(v) for v in camera["simulation_render_resolution"]]
        if len(render_resolution) != 2 or any(value < 64 for value in render_resolution):
            raise ValueError("simulation render resolution is invalid")

    observation = cfg["observation"]
    if int(observation["max_neighbors"]) != agents - 1:
        raise ValueError("max_neighbors must equal agents_per_world - 1")
    if int(observation["depth_frame_stack"]) < 2:
        raise ValueError("fixed-camera partial observability requires stacked depth frames")
    local_shape = [int(value) for value in observation["local_map_shape_zyx"]]
    if len(local_shape) != 3 or any(value < 4 for value in local_shape):
        raise ValueError("local_map_shape_zyx must contain three useful dimensions")

    mapping = cfg["mapping"]
    from .evaluation_startup import startup_retry_settings
    startup_retry_settings(cfg['training'])
    from .large_patch_cleanup import cleanup_settings
    cleanup_cfg=cleanup_settings(mapping)
    if cleanup_cfg['enabled']:
        if reference_mode(cfg) not in ('observed_viewpoint_pose_v3', 'learned_viewpoint_pose_v1'):
            raise ValueError('large patch cleanup requires v3 observed viewpoint references')
        if (cfg.get('completion',{}).get('mode')!='bounded_cleanup' or
                not cfg.get('completion',{}).get('task_aware',False)):
            raise ValueError('large patch cleanup requires bounded task-aware completion')
        if cleanup_cfg['minimum_unknown_height_m']>float(scenario['size_m'][2]):
            raise ValueError('cleanup minimum unknown height exceeds map height')
        stride=max(1,round(cleanup_cfg['cell_size_m']/float(mapping['resolution_m'])))
        if any(int(v)%stride for v in mapping['global_shape_zyx'][1:]):
            raise ValueError('cleanup coarse cells must divide horizontal map dimensions')
    elif cfg.get('completion',{}).get('task_aware',False):
        raise ValueError('task-aware completion requires large patch cleanup')
    reference_mode(cfg)
    if reference_mode(cfg) in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3'):
        from .observed_viewpoint_reference import viewpoint_reference_settings
        viewpoint_reference_settings(mapping)
    if reference_mode(cfg) in ('observed_viewpoint_pose_v2','observed_viewpoint_pose_v3'):
        if not observation.get('boundary_features') or int(observation['ego_dim']) != 21:
            raise ValueError('v2 references require explicit six-sided boundary features and ego_dim=21')
        if observation['local_map_channels'] != ['unknown','free','occupied','assigned_region','teammate_recent','flight_allowed']:
            raise ValueError('v2 references require the flight_allowed map channel')
        if int(cfg['network']['critic_agent_state_dim'])<34:
            raise ValueError('boundary-aware critic must retain ego, task and peer-distance features')
    if reference_mode(cfg)=='observed_viewpoint_pose_v3':
        if observation.get('critic_state_version')!='normalized_position_v2' or int(cfg['network']['critic_agent_state_dim'])<36:
            raise ValueError('v3 requires normalized critic peer distance and explicit XY position')
        settings=viewpoint_reference_settings(mapping)
        if not 0<float(settings['destination_stagnation_seconds'])<float(settings['destination_timeout_seconds']):
            raise ValueError('destination stagnation must precede its total timeout')
    map_resolution = _positive(mapping, "resolution_m")
    expected_shape = [int(round(float(scenario["size_m"][2]) / map_resolution)),
                      int(round(float(scenario["size_m"][1]) / map_resolution)),
                      int(round(float(scenario["size_m"][0]) / map_resolution))]
    if [int(v) for v in mapping["global_shape_zyx"]] != expected_shape:
        raise ValueError("mapping.global_shape_zyx is inconsistent with scene size/resolution")
    if int(mapping["depth_pixel_stride"]) < 1:
        raise ValueError("mapping depth pixel stride must be positive")
    layout = str(mapping.get("responsibility_layout", "grid"))
    regions = int(mapping.get("responsibility_regions", agents))
    if regions != agents:
        raise ValueError("velocity exploration requires one responsibility region per agent")
    if layout == "grid":
        grid = [int(v) for v in mapping["responsibility_grid"]]
        if len(grid) != 2 or min(grid) < 1 or math.prod(grid) != agents:
            raise ValueError("responsibility_grid must contain one grid cell per agent")
    elif layout == "radial_sectors":
        radius = _positive(mapping, "responsibility_reference_radius_m")
        if radius >= 0.5 * min(float(v) for v in scenario["size_m"][:2]):
            raise ValueError("responsibility_reference_radius_m must lie inside the map")
    else:
        raise ValueError("responsibility_layout must be grid or radial_sectors")
    if mapping.get("responsibility_coverage_mode", "voxel_volume") not in {
        "voxel_volume", "horizontal_columns"
    }:
        raise ValueError("invalid responsibility_coverage_mode")
    if not 0.0 < float(mapping["region_completion_fraction"]) <= 1.0:
        raise ValueError("region completion fraction must be in (0,1]")
    if 'team_completion_coverage' in mapping:
        volume_metric = mapping.get('evaluation_coverage_metric') == 'explorable_free_volume_v1'
        if mapping.get('responsibility_coverage_mode') != 'horizontal_columns' and not volume_metric:
            raise ValueError('team area completion requires horizontal-column coverage')
        if not 0 < float(mapping['team_completion_coverage']) <= 1:
            raise ValueError('team completion coverage must be in (0,1]')
    if mapping.get('evaluation_coverage_metric') == 'explorable_free_volume_v1':
        if (mapping.get('responsibility_coverage_mode') != 'voxel_volume' or
                cfg['observation'].get('coverage_feature_version') != 'observed_voxel_volume_v1'):
            raise ValueError('3D evaluation requires an observed-volume online policy feature contract')
        if any(float(cfg['reward'].get(key, 0.)) for key in
               ('assigned_new_area_m2','team_unique_new_area_m2','assigned_new_voxel','team_unique_new_voxel')):
            raise ValueError('3D objective uses deduplicated free-volume rewards, not legacy area/known-voxel rewards')
        _positive(cfg['reward'], 'assigned_new_free_volume_m3')

    network = cfg["network"]
    width = int(network["attention_width"])
    heads = int(network["attention_heads"])
    if width < 64 or heads < 1 or width % heads:
        raise ValueError("attention width must be >=64 and divisible by the head count")
    if int(network["attention_layers"]) < 1 or int(network["gru_hidden_size"]) < 64:
        raise ValueError("network is too small for the declared contract")

    teacher = cfg.get('training_teacher', {})
    for key in ('enabled', 'reward_enabled', 'imitation_enabled'):
        if key in teacher and type(teacher[key]) is not bool:
            raise ValueError(f'training_teacher.{key} must be boolean')
    if teacher.get('enabled', False):
        if teacher.get('version') != 'observed_viewpoint_teacher_v1':
            raise ValueError('unsupported training teacher version')
        if policy_hz != 10.:
            raise ValueError('the first observed viewpoint teacher requires 10 Hz')
        weight = float(teacher.get('imitation_initial_weight', .1))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('invalid teacher imitation weight')
        if int(teacher.get('imitation_decay_transitions', 1000000)) < 1:
            raise ValueError('invalid teacher imitation decay budget')

    reward = cfg["reward"]
    from .coverage_information_gain import coverage_information_gain_settings
    gain_ramp = coverage_information_gain_settings(reward)
    if gain_ramp is not None:
        if mapping.get('evaluation_coverage_metric') != 'explorable_free_volume_v1':
            raise ValueError('information gain coverage ramp requires measured three-dimensional free-volume coverage')
        if gain_ramp[1] > float(mapping.get('team_completion_coverage', 0.)):
            raise ValueError('information gain coverage ramp must reach its maximum by the completion target')
        _positive(reward, 'information_gain_cap')
    from .coverage_completion import coverage_milestone_settings
    milestones = coverage_milestone_settings(reward, target=mapping.get('team_completion_coverage'))
    if milestones and mapping.get('evaluation_coverage_metric') != 'explorable_free_volume_v1':
        raise ValueError('coverage milestone rewards require measured three-dimensional free-volume coverage')
    if not 0.0 < float(reward.get("total_scale", 1.0)) <= 1.0:
        raise ValueError("reward.total_scale must be in (0,1]")
    yaw_action_weight = float(reward.get("reference_yaw_action_weight", -1.0))
    if not math.isfinite(yaw_action_weight) or yaw_action_weight < 0.0:
        raise ValueError("reference_yaw_action_weight must be non-negative")
    _positive(reward, "reference_yaw_time_constant_s")
    forward_action_weight = float(reward.get("reference_forward_action_weight", -1.0))
    if not math.isfinite(forward_action_weight) or forward_action_weight < 0.0:
        raise ValueError("reference_forward_action_weight must be non-negative")
    cruise_fraction = float(reward.get("reference_forward_cruise_fraction", -1.0))
    if not math.isfinite(cruise_fraction) or not 0.0 <= cruise_fraction <= 1.0:
        raise ValueError("reference_forward_cruise_fraction must be in [0, 1]")

    ppo = cfg["ppo"]
    if ppo.get('gradient_clip_mode','joint') not in ('joint','separate_actor_critic'):
        raise ValueError('unknown gradient_clip_mode')
    schedule = ppo.get('learning_rate_schedule', 'constant')
    if schedule not in {'constant', 'linear', 'long_run_warmup_cosine'}:
        raise ValueError('unknown learning rate schedule')
    if schedule == 'long_run_warmup_cosine':
        from .velocity_long_run import long_run_learning_rate
        long_run_learning_rate(ppo, ppo['long_run_schedule']['origin_update'])
    rollout_steps = int(ppo["num_steps"])
    sequence = int(ppo["recurrent_sequence_length"])
    if rollout_steps < sequence or rollout_steps % sequence:
        raise ValueError("num_steps must be divisible by recurrent_sequence_length")
    if int(ppo["update_epochs"]) < 1 or int(ppo["num_minibatches"]) < 1:
        raise ValueError("PPO update counts must be positive")
    if not (0.0 < float(ppo["clip_ratio"]) < 1.0):
        raise ValueError("clip_ratio must be in (0, 1)")
    for key in ("learning_rate", "max_grad_norm", "value_coefficient"):
        _positive(ppo, key)
    if 'value_clip_range' in ppo:
        _positive(ppo,'value_clip_range')
    gamma = per_step_discount(float(ppo["gamma_per_second"]), policy_hz)
    gae_lambda = per_step_discount(float(ppo["gae_lambda_per_second"]), policy_hz)
    if not math.isclose(float(ppo["gamma_per_step"]), gamma, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("gamma_per_step is inconsistent with physical time")
    if not math.isclose(float(ppo["gae_lambda_per_step"]), gae_lambda, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("gae_lambda_per_step is inconsistent with physical time")

    reset = cfg["reset"]
    if reset.get("scope") != "whole_swarm_world" or not bool(reset.get("preserve_other_worlds")):
        raise ValueError("reset must affect one whole swarm world and preserve every peer world")
    required_state = {
        "vehicle_state",
        "map",
        "information_ledger",
        "rule_assignment",
        "depth_history",
        "action_filter",
        "actor_memory",
        "episode_statistics",
    }
    if lidar:
        required_state.update(('lidar_scan', 'lidar_validity_history'))
    if cfg.get('dynamic_pedestrians', {}).get('enabled', False):
        required_state.update(('pedestrian_tracks', 'pending_static_endpoints'))
    if cfg.get('completion', {}).get('mode') == 'bounded_cleanup':
        required_state.add('completion_phase')
    if milestones:
        required_state.add('reward_milestones')
    if reference_mode(cfg) in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3', 'learned_viewpoint_pose_v1'):
        required_state.add('viewpoint_reference')
    if cleanup_cfg['enabled']:required_state.add('large_patch_cleanup')
    if set(reset.get("cleared_state", [])) != required_state:
        raise ValueError("reset cleared_state does not cover the full episode state")
    from .learned_viewpoint import validate_student_policy
    validate_student_policy(cfg)


def load_velocity_exploration_config(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("velocity exploration configuration root must be a mapping")
    validate_velocity_exploration_config(cfg)
    cfg["_config_path"] = str(resolved)
    return cfg

