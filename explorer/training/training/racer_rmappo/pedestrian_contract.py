"""Dependency-free dynamic-pedestrian training contract."""
import math


def validate_pedestrians(cfg):
    d = cfg['dynamic_pedestrians']; p = d['perception']
    if d.get('version') != 'mid360_tracked_pedestrians_v1':
        raise ValueError('unknown pedestrian scene version')
    s = cfg['student_viewpoint']
    if s.get('dynamic_obstacle_version') != 'tracked_cylinders_v1' or s.get('fusion_version') != 'modality_attention_gru_v3':
        raise ValueError('pedestrians require tracked cylinders and multimodal Actor')
    for obj, keys in ((d, ('radius_m','height_m','path_half_length_m','safe_margin_m','prediction_horizon_s')),
                     (p, ('range_bin_m','cluster_voxel_m','minimum_visible_height_m','maximum_diameter_m',
                          'minimum_radius_m','minimum_height_m','acceleration_std_mps2','measurement_std_m',
                          'association_mahalanobis_sq','association_distance_m','track_timeout_s',
                          'map_exclusion_margin_m','static_evidence_timeout_s','static_confirmation_s'))):
        for key in keys:
            if not math.isfinite(float(obj[key])) or obj[key] <= 0:
                raise ValueError(f'invalid pedestrian {key}')
    for obj, keys in ((d, ('count',)), (p, ('azimuth_bins','minimum_points','maximum_tracks','actor_slots','confirmation_hits','static_confirmation_scans'))):
        for key in keys:
            if type(obj[key]) is not int or obj[key] < 1:
                raise ValueError(f'invalid pedestrian {key}')
    if p['actor_slots'] > p['maximum_tracks'] or p['static_evidence_timeout_s'] < p['static_confirmation_s']:
        raise ValueError('invalid pedestrian storage/evidence window')
    for value in (*d['speed_mps'], d['near_weight'], d['ttc_weight'], p['surface_center_offset_m']):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError('invalid pedestrian speed/cost/offset')
    if len(d['speed_mps']) != 2 or d['speed_mps'][1] < d['speed_mps'][0]:
        raise ValueError('invalid pedestrian speed range')
    if not math.isfinite(float(p['ground_z_m'])) or p['ground_z_m'] != 0.:
        raise ValueError('current pedestrian scene requires a flat ground at z=0')
    if min(cfg['scenario']['size_m'][:2])/2 <= d['path_half_length_m']+d['radius_m']+1:
        raise ValueError('pedestrian paths do not fit scene')
