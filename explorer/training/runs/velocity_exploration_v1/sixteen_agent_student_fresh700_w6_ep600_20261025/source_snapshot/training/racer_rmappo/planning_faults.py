"""Explicit diagnostic map faults; never enabled in normal exploration runs.

The overlay changes the planner snapshot only. Real depth, the fused map,
trusted prior, sensor novelty and physical scene are untouched. This tests the
executor's reaction to changed occupancy, not detection of a moving obstacle.
"""
from dataclasses import replace
import math
import numpy as np
from .exploration_mapping import FREE, OCCUPIED


class DiagnosticMapOverlay:
    def __init__(self, mapper, position_m):
        self.mapper = mapper
        self.spec = mapper.spec
        self.cell = self.spec.index(position_m)
        if not self.spec.contains(self.cell):
            raise ValueError('diagnostic cell outside map')
        self.active = False

    @property
    def episode_id(self):
        return self.mapper.episode_id

    @property
    def revision(self):
        return self.mapper.revision + int(self.active)

    def fuse(self, *args, **kwargs):
        return self.mapper.fuse(*args, **kwargs)

    def activate(self):
        if self.active or self.mapper.snapshot().state[self.cell] != FREE:
            raise ValueError('fault requires a previously free cell and single activation')
        self.active = True

    def snapshot(self):
        original = self.mapper.snapshot()
        if not self.active:
            return original
        state = original.state.copy()
        state[self.cell] = OCCUPIED
        state.setflags(write=False)
        return replace(original, state=state, revision=self.revision)


class MovingMapFault:
    stop_after_safe_stop = True

    def __init__(self, overlay, trigger_time_s, minimum_speed_mps=.1):
        if not math.isfinite(trigger_time_s) or trigger_time_s < 0 or minimum_speed_mps <= 0:
            raise ValueError('invalid fault trigger')
        self.overlay, self.trigger_time_s, self.minimum_speed_mps = overlay, trigger_time_s, minimum_speed_mps

    def __call__(self, now, state, trajectory, mode, report):
        if (not self.overlay.active and mode=='EXECUTING' and now>=self.trigger_time_s
                and state['speed_mps']>=self.minimum_speed_mps):
            self.overlay.activate()
            report['events'].append(dict(event='DIAGNOSTIC_MAP_CHANGE',time_s=now,
                speed_mps=state['speed_mps'],cell=self.overlay.cell,
                trajectory_id=trajectory.trajectory_id,map_revision=self.overlay.revision,
                source='synthetic_planner_snapshot_overlay',real_sensor_map_modified=False))


def audit_map_fault_brake(report, overlay, limits, control_dt):
    changes=[e for e in report['events'] if e['event']=='DIAGNOSTIC_MAP_CHANGE']
    invalid=[e for e in report['events'] if e['event']=='REFERENCE_INVALIDATED']
    brakes=[e for e in report['events'] if e['event']=='BRAKE_REQUEST' and e['reason']=='MAP_INVALIDATED']
    stops=[e for e in report['events'] if e['event']=='SAFE_STOP']
    checks=dict(fault_injected_while_moving=len(changes)==1 and changes[0]['speed_mps']>=.1,
        map_change_detected=bool(invalid),map_invalidated_brake_certified=bool(brakes) and all(e['certificate']['passed'] for e in brakes),
        invalid_reference_not_executed=False,update_reaction_within_control_step=False,
        stopped_after_map_change=bool(stops) and report['stop_reason']=='DIAGNOSTIC_SAFE_STOP',
        injected_obstacle_gap=False)
    latency=gap=None
    if changes:
        fault=changes[0]
        rows=[r for r in report['trace'] if r['time_s']>fault['time_s']+1e-8]
        checks['invalid_reference_not_executed']=bool(rows) and all(r['trajectory_id']!=fault['trajectory_id'] for r in rows)
        if invalid:
            latency=invalid[0]['time_s']-fault['time_s']
            checks['update_reaction_within_control_step']=0<=latency<=control_dt+1e-8
        positions=np.array([s['position_m'] for row in rows for s in row['substeps']])
        if len(positions):
            center=overlay.spec.center(overlay.cell)
            distances=np.linalg.norm(np.maximum(np.abs(positions-center)-overlay.spec.resolution/2,0),axis=1)
            gap=float(distances.min()-limits.radius)
            checks['injected_obstacle_gap']=gap>=limits.obstacle_gap
    report['checks'].update({k:bool(v) for k,v in checks.items()})
    report.update(case='map_invalidation',diagnostic_map_fault=dict(
        synthetic=True,real_depth_unchanged=True,physical_scene_unchanged=True,
        not_a_dynamic_obstacle_detection_test=True,cell=overlay.cell,
        reaction_sim_time_s=latency,min_injected_voxel_surface_gap_m=gap,
        final_speed_mps=report['trace'][-1]['speed_mps'] if report['trace'] else None))
    report['passed']=all(report['checks'].values())
