"""Reconstruct planner bounds from recorded physical bounds and tracking margin.

Independent of the planner helper. Historical reports retain their original
reference-only bounds; v2 must also supply matching metadata.
"""
import math
import numpy as np


def reference_bounds(report):
    scene=report['config']['scene']
    lo=np.array(scene['flight_bounds_min_m'],dtype=float);hi=np.array(scene['flight_bounds_max_m'],dtype=float)
    protocol=report.get('flight_bound_protocol','control_hull_v1')
    if protocol=='control_hull_v1':return lo,hi
    if protocol!='tracking_tube_v2':raise ValueError('unknown flight-bound protocol')
    margin=report['task_config']['planning']['tracking_margin_m'];record=report['reference_flight_bounds']
    if not math.isfinite(margin) or margin<0:raise ValueError('invalid reference margin')
    if (not np.array_equal(record['physical_lower_m'],lo) or not np.array_equal(record['physical_upper_m'],hi) or
            record['tracking_margin_m']!=margin):raise ValueError('physical bounds metadata mismatch')
    lo=lo+margin;hi=hi-margin
    if (not np.all(lo<hi) or not np.array_equal(record['lower_m'],lo) or not np.array_equal(record['upper_m'],hi)):
        raise ValueError('reference bounds metadata mismatch')
    return lo,hi
