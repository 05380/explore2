"""MID360-only observation contract; no Isaac/Torch imports required."""
from __future__ import annotations

import copy
import math


MID360 = 'mid360_lidar_v1'


def uses_mid360(cfg):
    return cfg.get('perception', {}).get('type') == MID360


def validate_mid360(cfg):
    if not uses_mid360(cfg):
        if cfg.get('dynamic_pedestrians', {}).get('enabled', False):
            raise ValueError('tracked pedestrians currently require MID360 perception')
        if cfg.get('perception', {}).get('type') not in (None, 'depth_camera_v1'):
            raise ValueError('unknown perception type')
        return
    p, timing = cfg['perception'], cfg['timing']
    if p.get('scan_pattern') != 'nonrepeating_uniform_surrogate_v1':
        raise ValueError('MID360 requires an explicit approximate scan pattern')
    for key in ('scan_hz', 'point_rate_hz', 'min_range_m', 'max_range_m'):
        if not math.isfinite(float(p[key])) or float(p[key]) <= 0:
            raise ValueError(f'perception.{key} must be positive and finite')
    if p['max_range_m'] <= p['min_range_m']:
        raise ValueError('invalid lidar range')
    for rate in (timing['physics_hz'], timing['policy_hz'], p['point_rate_hz']):
        ratio = float(rate) / p['scan_hz']
        if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1.e-9):
            raise ValueError('physics/policy/point rates must be multiples of lidar scan_hz')
    if timing['map_fusion_hz'] != p['scan_hz']:
        raise ValueError('MID360 fusion must consume every scan exactly once at scan_hz')
    if p['point_rate_hz'] < timing['physics_hz']:
        raise ValueError('lidar needs at least one emitted ray per physics tick')
    for key in ('mount_position_body_m', 'mount_rpy_deg'):
        if len(p[key]) != 3 or not all(math.isfinite(float(v)) for v in p[key]):
            raise ValueError(f'invalid lidar {key}')
    if p.get('body_axes') != 'FLU' or p.get('rotation_convention') != 'Rz_yaw_Ry_pitch_Rx_roll':
        raise ValueError('lidar extrinsics must declare FLU and Rz Ry Rx convention')
    lo, hi = p['vertical_fov_deg']
    if not -90 < lo < hi < 90 or p['horizontal_fov_deg'] != 360:
        raise ValueError('invalid MID360 angular coverage')
    if p.get('no_return_policy') != 'unknown':
        raise ValueError('unreturned lidar beams must not clear free space')
    if p.get('actor_image_size') != [64, 40]:
        raise ValueError('MID360 actor uses a 64 x 40 spherical range image')
    for key in ('mapping_ray_stride', 'fusion_chunk_rays'):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for box in p['self_occlusion_boxes']:
        if len(box['center_m']) != 3 or len(box['size_m']) != 3:
            raise ValueError('occlusion boxes require xyz center and size')
        if not all(math.isfinite(float(v)) for v in box['center_m'] + box['size_m']) or min(box['size_m']) <= 0:
            raise ValueError('invalid occlusion box')
        if all(abs(p['mount_position_body_m'][i]-box['center_m'][i]) <= box['size_m'][i]/2 for i in range(3)):
            raise ValueError('lidar optical origin must be outside self-occlusion solids')
    if cfg['observation'].get('range_validity_and_age') is not True:
        raise ValueError('MID360 actor must receive validity masks and frame age')
    if cfg['policy'].get('architecture') != 'student_viewpoint_velocity_v1':
        raise ValueError('MID360 currently supports the student viewpoint actor')
    if float(cfg['reward'].get('blind_motion_weight', 0.)) != 0.:
        raise ValueError('MID360 cannot use a front-camera reverse/lateral blind-motion penalty')
    if cfg['reward'].get('vehicle_dimensions_m') != cfg['vehicle']['dimensions_m']:
        raise ValueError('MID360 reward vehicle dimensions must match the physical vehicle dimensions')
    if cfg.get('training_teacher', {}).get('enabled', False):
        raise ValueError('MID360 supports pose supervision, not the legacy camera velocity teacher')
    if cfg['observation'].get('range_encoder_version') != 'circular_azimuth_v2':
        raise ValueError('MID360 requires versioned circular-azimuth range encoding')
    obs, net, student = cfg['observation'], cfg['network'], cfg['student_viewpoint']
    temporal = obs.get('scan_history_version') == 'relative_pose_time_v3'
    multimodal = student.get('fusion_version') == 'modality_attention_gru_v3'
    if obs.get('scan_history_version') not in (None,'relative_pose_time_v3') or student.get('fusion_version') not in (None,'modality_attention_gru_v3'):
        raise ValueError('unknown temporal/fusion contract')
    if temporal != multimodal:
        raise ValueError('frame attention requires relative pose/time history')
    if temporal:
        if obs.get('sensor_feature_version') != 'mid360_frames_pose_time_v3' or net['attention_width'] != 128:
            raise ValueError('v3 requires versioned history and 128-wide modality tokens')
    if student.get('goal_schedule_version') not in (None,'committed_pose_v3'):
        raise ValueError('unknown goal commitment contract')
    dynamic = cfg.get('dynamic_pedestrians', {}).get('enabled', False)
    if bool(student.get('dynamic_obstacle_version')) != dynamic:
        raise ValueError('dynamic scene and Actor obstacle contract must be enabled together')
    if dynamic:
        from .pedestrian_contract import validate_pedestrians
        validate_pedestrians(cfg)
    if net.get('critic_privileged_version') not in (None,'geometry_memory_v3','geometry_pedestrians_v4'):
        raise ValueError('unknown privileged critic contract')
    pedestrian_critic = net.get('critic_privileged_version') == 'geometry_pedestrians_v4'
    if pedestrian_critic and not dynamic:
        raise ValueError('pedestrian privileged critic requires a dynamic scene')
    if net.get('critic_privileged_version'):
        if (net.get('critic_privileged_agent_dim') != (38 if pedestrian_critic else 29) or net.get('critic_policy_memory_dim') != net['gru_hidden_size']
                or net['critic_global_map_channels'] != 7
                or cfg['mapping'].get('evaluation_coverage_metric') != 'explorable_free_volume_v1'):
            raise ValueError('privileged critic requires geometry, versioned state features and policy memory')
    score = p.get('map_ray_scoring',{})
    if score.get('version') != 'occluded_first_unknown_v2':
        raise ValueError('MID360 requires occluded_first_unknown_v2 map ray scoring')
    for key in ('rays_horizontal','rays_vertical','pose_batch_size'):
        if type(score.get(key)) is not int or score[key] < 1:
            raise ValueError(f'invalid map_ray_scoring.{key}')
    step = float(score.get('ray_step_m',0.))
    if not math.isfinite(step) or not 0 < step <= cfg['mapping']['resolution_m']/2:
        raise ValueError('visibility ray step must be at most half a voxel')
    teacher = cfg['mapping']['viewpoint_reference']
    for key in ('rays_horizontal','rays_vertical','ray_step_m'):
        if teacher[key] != score[key]:
            raise ValueError('teacher and visibility reward must use the same lidar ray geometry')
    if cfg['reward']['potential'].get('visibility_source') != 'occluded_first_unknown_v2':
        raise ValueError('MID360 visibility reward must declare its ray-score semantics')


def require_sensor_compatibility(saved, runtime):
    if uses_mid360(saved) or uses_mid360(runtime):
        if saved.get('perception') != runtime.get('perception'):
            raise ValueError('checkpoint/runtime lidar contract differs; camera weights cannot '
                             'be evaluated or resumed as MID360; train a lidar policy')
        for key in ('range_encoder_version','sensor_feature_version','scan_history_version','depth_frame_stack'):
            if saved.get('observation',{}).get(key) != runtime.get('observation',{}).get(key):
                raise ValueError(f'checkpoint/runtime {key} differs; retrain the versioned lidar policy')
        if saved.get('reward',{}).get('potential',{}).get('visibility_source') != runtime.get('reward',{}).get('potential',{}).get('visibility_source'):
            raise ValueError('checkpoint/runtime visibility reward semantics differ')
        if (saved.get('dynamic_pedestrians') != runtime.get('dynamic_pedestrians') or
                saved.get('student_viewpoint', {}).get('dynamic_obstacle_version') != runtime.get('student_viewpoint', {}).get('dynamic_obstacle_version')):
            raise ValueError('checkpoint/runtime pedestrian contract differs; use a matching dynamic policy')


def configure_native_perception(isaac, experiment):
    """Keep camera calibration out of the lidar runtime; called by both entrypoints."""
    validate_mid360(experiment)
    if uses_mid360(experiment):
        isaac['lidar'] = copy.deepcopy(experiment['perception'])
        isaac.pop('camera', None)
    else:
        from .velocity_exploration_contract import resize_pinhole_intrinsics
        isaac['camera'].update(min_depth_m=.2, max_depth_m=10.)
        width, height = experiment['camera']['simulation_render_resolution']
        isaac['camera'] = resize_pinhole_intrinsics(isaac['camera'], width, height)


def configure_vehicle_geometry(vehicle, experiment):
    if uses_mid360(experiment):
        for key, value in zip(('length_m', 'width_m', 'height_m'), experiment['vehicle']['dimensions_m']):
            vehicle['geometry'][key] = float(value)
