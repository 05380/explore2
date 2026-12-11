"""Versioned soft task references; these never execute a flight command."""

REFERENCE_MODES = ("frontier_centroid_v1", "region_bearing_v1", 'frontier_centroid_xyz_v1',
                   'observed_viewpoint_pose_v1', 'observed_viewpoint_pose_v2', 'observed_viewpoint_pose_v3',
                   'learned_viewpoint_pose_v1')


def validate_reference_mode(value):
    value = str(value)
    if value not in REFERENCE_MODES:
        raise ValueError(f"unknown velocity reference mode: {value}")
    return value


def reference_mode(cfg):
    return validate_reference_mode(cfg.get("mapping", {}).get("reference_mode", REFERENCE_MODES[0]))


def require_reference_compatibility(saved_config, runtime_config, *, allow_transfer=False):
    saved, current = reference_mode(saved_config), reference_mode(runtime_config)
    changed = saved != current
    if saved == current == 'learned_viewpoint_pose_v1':
        changed |= saved_config.get('student_viewpoint') != runtime_config.get('student_viewpoint')
    from .large_patch_cleanup import cleanup_settings
    changed |= cleanup_settings(saved_config.get('mapping',{}))!=cleanup_settings(runtime_config.get('mapping',{}))
    if saved == current and saved in ('observed_viewpoint_pose_v1','observed_viewpoint_pose_v2','observed_viewpoint_pose_v3'):
        from .observed_viewpoint_reference import viewpoint_reference_settings
        changed |= (viewpoint_reference_settings(saved_config['mapping']) !=
                    viewpoint_reference_settings(runtime_config['mapping']))
    if changed and not allow_transfer:
        raise ValueError("checkpoint/runtime reference mode differs; controlled training transfer requires explicit --allow-reference-transfer")
    return changed
