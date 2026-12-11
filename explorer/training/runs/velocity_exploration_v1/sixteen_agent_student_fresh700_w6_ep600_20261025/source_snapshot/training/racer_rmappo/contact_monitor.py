"""Full-articulation contact reports with explicit impulse-to-force units.

Isaac 2023.1's tensor contact view can return zero for a rotor link while the
PhysX contact callback reports an impact. Use the callback for every rigid body
and clear the accumulator before each physics substep (also on reset).
Some GPU articulation contacts report zero impulse. Non-positive PhysX contact
separation is therefore an independent collision signal; never fabricate force.
"""
from __future__ import annotations

import math
from typing import Iterable


class ContactImpulseAccumulator:
    """Sum point impulse magnitudes per body within one physics step.

    Summing magnitudes avoids cancellation between contacts on opposite sides.
    A force here is a substep average in N, not an instantaneous peak force.
    """

    def __init__(self, body_paths: Iterable[str], physics_dt: float) -> None:
        self.body_paths = tuple(sorted(set(body_paths)))
        self.physics_dt = float(physics_dt)
        if not self.body_paths:
            raise ValueError("contact monitor requires at least one rigid body")
        if not math.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise ValueError("contact monitor physics_dt must be positive and finite")
        self.clear()

    def clear(self) -> None:
        self._impulses = dict.fromkeys(self.body_paths, 0.0)
        self._touching = set()

    def add_contact(self, actor0: str, actor1: str, impulses, separations=()) -> None:
        tracked = {actor0, actor1}.intersection(self._impulses)
        if not tracked:
            return
        magnitude = 0.0
        for impulse in impulses:
            values = tuple(float(v) for v in impulse)
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError("invalid PhysX contact impulse")
            magnitude += math.sqrt(sum(v * v for v in values))
        gaps = tuple(float(x) for x in separations)
        if not all(math.isfinite(x) for x in gaps):
            raise ValueError("invalid PhysX contact separation")
        if any(x <= 0.0 for x in gaps):
            self._touching.update(tracked)
        for actor in tracked:
            self._impulses[actor] += magnitude

    def forces_n(self) -> dict[str, float]:
        return {path: value / self.physics_dt for path, value in self._impulses.items()}

    def touching_bodies(self) -> tuple[str, ...]:
        self.forces_n()  # Preserve fail-closed callback error handling.
        return tuple(sorted(self._touching))

    def configuration(self) -> dict:
        return {
            "source": "physx_contact_report",
            "force_units": "N",
            "geometry_collision_rule": "PhysX contact separation <= 0 m",
            "aggregation": "sum_point_impulse_magnitudes_per_body_per_physics_substep",
            "body_paths": list(self.body_paths),
            "physics_dt": self.physics_dt,
        }


class IsaacContactMonitor(ContactImpulseAccumulator):
    """Prepare reporters before SimulationContext.reset; own the subscription."""

    def __init__(self, stage, drone_root_path: str, physics_dt: float) -> None:
        from pxr import Usd, UsdPhysics, PhysxSchema, PhysicsSchemaTools
        from omni.physx import get_physx_simulation_interface

        root = stage.GetPrimAtPath(drone_root_path)
        if not root.IsValid():
            raise ValueError(f"missing drone root: {drone_root_path}")
        bodies = [prim for prim in Usd.PrimRange(root)
                  if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                  and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()]
        super().__init__((str(prim.GetPath()) for prim in bodies), physics_dt)
        articulation_roots = [prim for prim in Usd.PrimRange(root)
                              if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        self.reporter_paths = sorted({str(prim.GetPath()) for prim in bodies + articulation_roots})
        self.report_events_seen = 0
        self.report_points_seen = 0
        self.report_actor_pairs = set()
        self.minimum_reported_separation_m = None
        self.max_reported_impulse = 0.0
        self.max_accumulated_force_n = 0.0
        for prim in bodies + articulation_roots:
            reporter = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            reporter.CreateThresholdAttr().Set(0.0)
        self._decode_path = PhysicsSchemaTools.intToSdfPath
        self._callback_error = None
        self._subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contact_report
        )

    def _on_contact_report(self, headers, data) -> None:
        try:
            for header in headers:
                self.report_events_seen = getattr(self, "report_events_seen", 0) + 1
                self.report_points_seen = getattr(self, "report_points_seen", 0) + header.num_contact_data
                if not hasattr(self, "report_actor_pairs"):
                    self.report_actor_pairs = set()
                self.report_actor_pairs.add((str(self._decode_path(header.actor0)),
                                             str(self._decode_path(header.actor1))))
                # CONTACT_LOST and speculative contacts may have no impulses.
                start = header.contact_data_offset
                stop = start + header.num_contact_data
                impulses = [tuple(data[index].impulse) for index in range(start, stop)]
                gaps = [float(data[index].separation) for index in range(start, stop)]
                if gaps:
                    previous = getattr(self, "minimum_reported_separation_m", None)
                    self.minimum_reported_separation_m = min(gaps + ([] if previous is None else [previous]))
                for impulse in impulses:
                    self.max_reported_impulse = max(getattr(self, "max_reported_impulse", 0.),
                                                   math.sqrt(sum(float(x)**2 for x in impulse)))
                self.add_contact(
                    str(self._decode_path(header.actor0)),
                    str(self._decode_path(header.actor1)),
                    impulses, gaps,
                )
                self.max_accumulated_force_n = max(getattr(self, "max_accumulated_force_n", 0.),
                    max(ContactImpulseAccumulator.forces_n(self).values()))
        except Exception as error:
            # Exceptions swallowed by the simulator callback must not silently
            # turn into a collision-free rollout. Raise on the next read.
            self._callback_error = f"{type(error).__name__}: {error}"

    def forces_n(self) -> dict[str, float]:
        if self._callback_error is not None:
            raise RuntimeError(f"PhysX contact reporting failed: {self._callback_error}")
        return super().forces_n()

    def close(self) -> None:
        self._subscription = None
        self.clear()
