"""One Isaac process containing independent worlds with one swarm per world.

This is the native execution foundation for velocity_exploration_v1.  Physics,
controllers and cameras are batched, while reset_indices operates on whole
swarm worlds and never advances or truncates another world's episode.
"""

from __future__ import annotations

import gc
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from .independent_worlds import normalize_world_ids
from .isaac_single_env import (
    limit_vector_change,
    limit_velocity_command,
    limit_velocity_for_braking_distance,
    quaternion_yaw_wxyz,
    yaw_local_velocity_to_world,
)
from .physics_timing import PhysicsTimingAudit


def central_spawn_grid(
    agents: int = 16, *, spacing_m: float = 2.0, altitude_m: float = 1.5
) -> np.ndarray:
    if agents < 1 or spacing_m <= 0.0 or altitude_m <= 0.0:
        raise ValueError("invalid central spawn grid")
    side = int(math.ceil(math.sqrt(agents)))
    axis = (np.arange(side, dtype=np.float32) - 0.5 * (side - 1)) * float(spacing_m)
    xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)[:agents]
    return np.c_[xy, np.full(agents, altitude_m, dtype=np.float32)]


def sector_aligned_spawn_grid(agents=16, *, spacing_m=2., altitude_m=1.5):
    """Order central launch pads by bearing and initialize outward headings.

    This is an episode initial condition, not an exploration waypoint or a
    motion command. Region i points toward i*2pi/A in the radial scheduler.
    """
    spawn = central_spawn_grid(agents, spacing_m=spacing_m, altitude_m=altitude_m)
    width = 2*math.pi/agents
    angles = np.remainder(np.arctan2(spawn[:, 1], spawn[:, 0])+.5*width, 2*math.pi)
    order = np.argsort(angles, kind='stable')
    return spawn[order], (np.arange(agents, dtype=np.float32)*width)


class IsaacVectorSwarmProbe:
    def __init__(
        self,
        cfg: Mapping[str, object],
        limits,
        num_worlds: int,
        spawn_positions: Sequence[Sequence[float]],
        *,
        spacing_m: float = 180.0,
        world_obstacles: Sequence[Sequence[Mapping[str, object]]] | None = None,
        enable_depth: bool = True,
        depth_backend: str = "rtx",
        spawn_yaws: Sequence[float] | None = None,
    ) -> None:
        from omni.isaac.cloner import GridCloner
        from omni.isaac.core.simulation_context import SimulationContext
        from omni.isaac.core.utils.stage import get_current_stage
        from .flight_model import create_drone, create_controller, local_collision_size
        from omni_drones.robots import RobotBase
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        from .contact_monitor import IsaacContactMonitor

        if type(num_worlds) is not int or num_worlds < 1:
            raise ValueError("num_worlds must be a positive integer")
        spawn = np.asarray(spawn_positions, dtype=np.float32)
        if spawn.ndim != 2 or spawn.shape[1] != 3 or len(spawn) < 2 or not np.isfinite(spawn).all():
            raise ValueError("spawn_positions must be a finite A x 3 array with A >= 2")
        scene_size = np.asarray(cfg["scene"]["size_m"][:2], dtype=float)
        sensor_range = cfg['lidar']['max_range_m'] if depth_backend == 'mid360' else cfg['camera']['max_depth_m']
        if spacing_m < float(scene_size.max()) + 2.0 * float(sensor_range):
            raise ValueError("world spacing does not isolate scene geometry and camera ranges")
        lower = np.asarray(cfg["scene"]["flight_bounds_min_m"], dtype=float)
        upper = np.asarray(cfg["scene"]["flight_bounds_max_m"], dtype=float)
        if np.any(spawn < lower) or np.any(spawn > upper):
            raise ValueError("spawn grid is outside flight bounds")
        if world_obstacles is not None and (
            len(world_obstacles) != num_worlds
            or any(not isinstance(items, Sequence) for items in world_obstacles)
        ):
            raise ValueError("world_obstacles must provide one sequence per world")
        if depth_backend not in ("rtx", "raycast", "mid360"):
            raise ValueError("depth_backend must be rtx, raycast or mid360")

        self.cfg = cfg
        self.limits = limits
        self.num_worlds = num_worlds
        self.num_agents = int(len(spawn))
        self.device = torch.device(cfg["sim"]["device"])
        self.spawn_local = torch.as_tensor(spawn, dtype=torch.float32, device=self.device)
        headings = np.zeros(self.num_agents, dtype=np.float32) if spawn_yaws is None else np.asarray(spawn_yaws, dtype=np.float32)
        if headings.shape != (self.num_agents,) or not np.isfinite(headings).all():
            raise ValueError('spawn_yaws must contain one finite heading per agent')
        self.spawn_yaws = torch.as_tensor(headings, dtype=torch.float32, device=self.device)
        self.sim = None
        self.drone = None
        self.controller = None
        self.depth = None
        self.depth_backend = depth_backend if enable_depth else None
        self.monitors = []
        self._closed = False
        self.timing = PhysicsTimingAudit(
            float(cfg["sim"]["physics_dt"]), int(cfg["control"]["physics_steps_per_action"])
        )
        self.sim = SimulationContext(
            stage_units_in_meters=1.0,
            physics_dt=float(cfg["sim"]["physics_dt"]),
            rendering_dt=float(cfg["sim"]["rendering_dt"]),
            sim_params=dict(cfg["sim"]["params"]),
            backend="torch",
            device=str(self.device),
        )
        try:
            stage = get_current_stage()
            cloner = GridCloner(spacing=float(spacing_m))
            cloner.define_base_env("/World/envs")
            template = "/World/envs/env_0"
            UsdGeom.Xform.Define(stage, template)

            def obstacle(path, item):
                shape = str(item.get("shape", "box"))
                if shape == "box":
                    prim = UsdGeom.Cube.Define(stage, path)
                    prim.CreateSizeAttr(1.0)
                elif shape == "cylinder":
                    prim = UsdGeom.Cylinder.Define(stage, path)
                    prim.CreateRadiusAttr(0.5)
                    prim.CreateHeightAttr(1.0)
                    prim.CreateAxisAttr("Z")
                elif shape == "sphere":
                    prim = UsdGeom.Sphere.Define(stage, path)
                    prim.CreateRadiusAttr(0.5)
                else:
                    raise ValueError(f"unsupported obstacle shape: {shape}")
                position = [float(value) for value in item["position_m"]]
                size = [float(value) for value in item["size_m"]]
                if len(position) != 3 or len(size) != 3 or min(size) <= 0.0:
                    raise ValueError("invalid obstacle transform")
                prim.AddTranslateOp().Set(Gf.Vec3d(*position))
                yaw = float(item.get("yaw_rad", 0.0))
                if yaw:
                    prim.AddRotateZOp().Set(math.degrees(yaw))
                prim.AddScaleOp().Set(Gf.Vec3d(*size))
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
                return prim

            obstacle(
                template + "/Ground",
                {
                    "position_m": [0.0, 0.0, -0.05],
                    "size_m": [*scene_size.tolist(), 0.1],
                    "shape": "box",
                },
            )
            if world_obstacles is None:
                for item in cfg["scene"].get("obstacles", []):
                    obstacle(template + "/Scene/" + str(item["name"]), item)

            self.drone = create_drone(cfg)
            template_paths = [template + f"/{self.drone.name}_{agent}" for agent in range(self.num_agents)]
            self.drone.spawn(translations=spawn, prim_paths=template_paths)
            for path in template_paths:
                for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                proxy = obstacle(
                    path + "/base_link/VehicleCollisionEnvelope",
                    {"position_m": [0.0, 0.0, 0.0], "size_m": local_collision_size(self.drone, limits.dimensions_m), "shape": "box"},
                )
                proxy.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                collision = PhysxSchema.PhysxCollisionAPI.Apply(proxy.GetPrim())
                collision.CreateContactOffsetAttr().Set(0.02)
                collision.CreateRestOffsetAttr().Set(0.0)

            self.env_paths = cloner.generate_paths("/World/envs/env", num_worlds)
            origins = cloner.clone(
                source_prim_path=template,
                prim_paths=self.env_paths,
                replicate_physics=False,
                copy_from_source=True,
            )
            if world_obstacles is not None:
                for world_path, items in zip(self.env_paths, world_obstacles):
                    names = [str(item["name"]) for item in items]
                    if len(names) != len(set(names)):
                        raise ValueError("obstacle names must be unique inside each world")
                    for item in items:
                        obstacle(world_path + "/Scene/" + str(item["name"]), item)
            self.world_obstacle_counts = (
                [len(items) for items in world_obstacles]
                if world_obstacles is not None
                else [len(cfg["scene"].get("obstacles", []))] * num_worlds
            )
            self.origins = torch.as_tensor(origins, dtype=torch.float32, device=self.device)
            RobotBase._envs_positions = self.origins[:, None, :]
            self.paths = [
                f"{world_path}/{self.drone.name}_{agent}"
                for world_path in self.env_paths
                for agent in range(self.num_agents)
            ]
            cloner.filter_collisions(
                self.sim.get_physics_context().prim_path,
                "/World/IndependentSwarmCollisions",
                prim_paths=self.env_paths,
                global_paths=[],
            )
            self.monitors = [IsaacContactMonitor(stage, path, float(cfg["sim"]["physics_dt"])) for path in self.paths]
            if enable_depth and depth_backend == "rtx":
                from .shared_depth import SharedDepthCameras

                body_paths = {
                    f"env_{world}/drone_{agent}": f"{self.env_paths[world]}/{self.drone.name}_{agent}/base_link"
                    for world in range(num_worlds)
                    for agent in range(self.num_agents)
                }
                self.depth = SharedDepthCameras(
                    cfg["camera"], body_paths, self.sim, self.render_frame, self.timing.snapshot
                )
            elif enable_depth and depth_backend == 'mid360':
                from .mid360_sensor import RollingMid360
                ray_layouts = world_obstacles if world_obstacles is not None else [cfg['scene'].get('obstacles', []) for _ in range(num_worlds)]
                self.depth = RollingMid360(cfg['lidar'], scene_size, ray_layouts, origins,
                    agents_per_world=self.num_agents, physics_dt=float(cfg['sim']['physics_dt']),
                    peer_dimensions_m=limits.dimensions_m, device=self.device)
            elif enable_depth:
                from .batched_raycast_depth import BatchedRaycastDepth

                ray_layouts = (
                    world_obstacles
                    if world_obstacles is not None
                    else [cfg["scene"].get("obstacles", []) for _ in range(num_worlds)]
                )
                self.depth = BatchedRaycastDepth(
                    cfg["camera"],
                    scene_size,
                    ray_layouts,
                    origins,
                    agents_per_world=self.num_agents,
                    device=self.device,
                )
            self.sim.reset()
            self.drone.initialize(track_contact_forces=True)
            if tuple(self.drone.shape) != (num_worlds, self.num_agents):
                raise RuntimeError(
                    f"unexpected articulation shape {tuple(self.drone.shape)}; "
                    f"expected {(num_worlds, self.num_agents)}"
                )
            if list(self.drone.prim_paths) != self.paths:
                raise RuntimeError("articulation ordering differs from world-major/agent-major contract")
            self.controller = create_controller(cfg, self.drone)
            self.sim.add_physics_callback("racer_vector_swarm_clock", self.timing.on_physics_step)
            if self.depth is not None and depth_backend == "rtx":
                self.depth.initialize()

            self.spawn_world = self.spawn_local.unsqueeze(0) + self.origins.unsqueeze(1)
            self.target_position = self.spawn_world.clone()
            self.target_yaw = torch.zeros(num_worlds, self.num_agents, 1, device=self.device)
            self.last_world_velocity = torch.zeros(num_worlds, self.num_agents, 3, device=self.device)
            self.last_yaw_rate = torch.zeros(num_worlds, self.num_agents, 1, device=self.device)
            self.depth_needs_fresh_frame = torch.ones(num_worlds, dtype=torch.bool, device=self.device)
            self.reset_indices(range(num_worlds))
        except BaseException:
            self.close()
            raise

    @property
    def physics_dt(self) -> float:
        return self.timing.dt

    @property
    def policy_hz(self) -> float:
        return 1.0 / (self.timing.dt * self.timing.substeps)

    def render_frame(self) -> None:
        if self.depth_backend == 'mid360' and getattr(self.depth, 'people', None) is not None:
            self.depth.people.render(self.depth.ticks*self.depth.dt)
        self.timing.render_only(self.sim.render)

    def state(self, *, local: bool = False) -> torch.Tensor:
        state = self.drone.get_state(check_nan=False, env_frame=False)[..., :13].reshape(
            self.num_worlds, self.num_agents, 13
        ).clone()
        if local:
            state[..., :3] -= self.origins[:, None, :]
        survivors = getattr(self, 'survivors', None)
        if survivors is not None and not bool(survivors.alive.all()):
            frozen = survivors.failed_state.clone()
            frozen[..., 7:] = 0.
            if not local:
                frozen[..., :3] += self.origins[:, None, :]
            state = torch.where(survivors.alive[..., None], state, frozen)
        return state

    def park_retired_agents(self):
        """Move only failed articulations out of the mission; never reset peers."""
        survivors = getattr(self, 'survivors', None)
        if survivors is None or bool(survivors.alive.all()):
            return
        w, a = torch.nonzero(~survivors.alive, as_tuple=True)
        position = self.origins[w].clone()
        position += position.new_tensor([500., 500., 100.])
        position[:, 0] += 5.*a
        orientation = torch.zeros(len(w), 4, device=self.device)
        orientation[:, 0] = 1.
        self.drone.set_world_poses(position, orientation, env_indices=(w, a))
        self.drone.set_velocities(torch.zeros(len(w), 6, device=self.device), env_indices=(w, a))
        self.last_world_velocity[w, a] = 0.
        self.last_yaw_rate[w, a] = 0.
        self.sim._physics_sim_view.flush()

    def reset_indices(self, world_ids: Iterable[int]) -> None:
        ids = normalize_world_ids(world_ids, self.num_worlds)
        if not ids:
            return
        index = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if getattr(self, 'survivors', None) is not None:
            self.survivors.reset_indices(ids)
        self.drone._reset_idx(index, train=False)
        # 2026-10-16: clear only these worlds' integral, D filter and feedforward state.
        self.controller.reset(index)
        orientation = torch.zeros(len(ids), self.num_agents, 4, device=self.device)
        orientation[..., 0] = torch.cos(self.spawn_yaws*.5)
        orientation[..., 3] = torch.sin(self.spawn_yaws*.5)
        self.drone.set_world_poses(self.spawn_world[index], orientation, env_indices=index)
        self.drone.set_velocities(
            torch.zeros(len(ids), self.num_agents, 6, device=self.device), env_indices=index
        )
        self.sim._physics_sim_view.flush()
        self.target_position[index] = self.spawn_world[index]
        self.target_yaw[index] = self.spawn_yaws[None, :, None]
        self.last_world_velocity[index] = 0.0
        self.last_yaw_rate[index] = 0.0
        self.depth_needs_fresh_frame[index] = True
        if self.depth_backend == 'mid360':
            self.depth.reset_indices(ids)
        for world in ids:
            start = world * self.num_agents
            for monitor in self.monitors[start : start + self.num_agents]:
                monitor.clear()

    def capture_depth(self, warmup_frames: int = 1, *, world_mask=None):
        if self.depth is None:
            raise RuntimeError("depth cameras are disabled")
        if self.depth_backend == 'mid360':
            return self.depth.capture(world_mask)
        if self.depth_backend == "raycast":
            before = self.timing.snapshot()
            result = self.depth.capture(self.state(local=False))
            if self.timing.snapshot() != before:
                raise RuntimeError("raycast depth capture advanced physical time/control")
        else:
            result = self.depth.capture(warmup_frames=warmup_frames)
        self.depth_needs_fresh_frame[:] = False
        return result

    def _bounded_commands(self, commands: torch.Tensor) -> torch.Tensor:
        commands = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if commands.shape != (self.num_worlds, self.num_agents, 4):
            raise ValueError("commands must have shape [world, agent, 4]")
        result = limit_velocity_command(commands, self.limits.speed, self.limits.yaw_rate)
        result[..., 2].clamp_(-self.limits.descent, self.limits.ascent)
        return result

    def step_velocity(self, commands_body: torch.Tensor) -> dict[str, object]:
        """Hold one body-frame velocity action for the configured policy interval."""
        commands = self._bounded_commands(commands_body)
        survivors = getattr(self, 'survivors', None)
        if survivors is not None:
            survivors.begin_step()
            commands = commands.masked_fill(~survivors.alive[..., None], 0.)
        before = self.timing.snapshot()
        lower_local = torch.as_tensor(
            self.cfg["scene"]["flight_bounds_min_m"], dtype=torch.float32, device=self.device
        )
        upper_local = torch.as_tensor(
            self.cfg["scene"]["flight_bounds_max_m"], dtype=torch.float32, device=self.device
        )
        margin = float(self.cfg["control"].get("reference_boundary_margin_m", 1.0))
        lower = lower_local + margin + self.origins[:, None, :]
        upper = upper_local - margin + self.origins[:, None, :]
        collision = torch.zeros(self.num_worlds, self.num_agents, dtype=torch.bool, device=self.device)
        dynamic_collision = torch.zeros_like(collision)
        out_of_bounds = torch.zeros_like(collision)
        finite = torch.ones_like(collision)
        maximum_contact = torch.zeros(self.num_worlds, self.num_agents, device=self.device)

        for _ in range(self.timing.substeps):
            root = self.state(local=False)
            yaw = quaternion_yaw_wxyz(root[..., 3:7])
            desired_world = yaw_local_velocity_to_world(commands[..., :3], yaw)
            world_velocity = limit_vector_change(
                self.last_world_velocity,
                desired_world,
                self.limits.acceleration * self.physics_dt,
            )
            world_velocity = limit_velocity_for_braking_distance(
                root[..., :3],
                world_velocity,
                lower.expand_as(root[..., :3]),
                upper.expand_as(root[..., :3]),
                self.limits.acceleration,
            )
            yaw_delta = (commands[..., 3:4] - self.last_yaw_rate).clamp(
                -float(self.cfg["control"].get("max_yaw_acceleration_rps2", 2.0)) * self.physics_dt,
                float(self.cfg["control"].get("max_yaw_acceleration_rps2", 2.0)) * self.physics_dt,
            )
            yaw_rate = self.last_yaw_rate + yaw_delta
            self.last_world_velocity.copy_(world_velocity.detach())
            self.last_yaw_rate.copy_(yaw_rate.detach())
            self.target_position.add_(world_velocity * self.physics_dt)
            self.target_position.copy_(torch.maximum(torch.minimum(self.target_position, upper), lower))
            self.target_yaw.copy_(self.controller.advance_yaw_reference(
                self.target_yaw, yaw_rate, yaw.unsqueeze(-1)))

            rotors = self.controller(
                root,
                target_pos=None if self.controller.velocity_control else self.target_position,
                target_vel=world_velocity,
                target_yaw=self.target_yaw,
                target_yaw_rate=yaw_rate,
            )
            if survivors is not None:
                rotors = rotors.masked_fill(~survivors.alive[..., None], -1.)
            if not torch.isfinite(rotors).all():
                raise RuntimeError("non-finite vector-swarm controller output")
            self.drone.apply_action(rotors)
            # One batched controller/force call owns all W x A vehicles on this
            # physics tick.  PhysicsTimingAudit counts calls, while the tensor
            # shape above proves how many vehicles the call covered.
            self.timing.controller_updates += 1
            self.timing.force_applications += 1
            for monitor in self.monitors:
                monitor.clear()
            self.sim.step(render=False)

            local = self.state(local=True)
            if self.depth_backend == 'mid360':
                if self.depth.people is not None:
                    previous_local = root.clone()
                    previous_local[..., :3] -= self.origins[:, None]
                    hit = self.depth.people.collision(previous_local, local, self.depth.ticks*self.depth.dt,
                                                      self.physics_dt, self.limits.dimensions_m)
                    if survivors is not None:
                        hit &= survivors.alive
                    dynamic_collision |= hit
                    collision |= hit
                self.depth.advance(root, self.state(local=False),
                                   None if survivors is None else survivors.alive)
            out_of_bounds |= ((local[..., :3] < lower_local) | (local[..., :3] > upper_local)).any(-1)
            finite &= torch.isfinite(local).all(-1)
            for flat, monitor in enumerate(self.monitors):
                world, agent = divmod(flat, self.num_agents)
                force = max(monitor.forces_n().values(), default=0.0)
                touching = bool(monitor.touching_bodies())
                maximum_contact[world, agent] = max(float(maximum_contact[world, agent]), force)
                collision[world, agent] |= touching or force > float(
                    self.cfg["collision"]["contact_force_threshold_n"]
                )
            if survivors is not None:
                survivors.record(collision, out_of_bounds, local)
                self.park_retired_agents()
        if survivors is not None:
            collision = survivors.new_collision.clone()
            out_of_bounds = survivors.new_bounds.clone()
        timing = self.timing.verify_action(before)
        return {
            "state": self.state(local=True),
            "applied_world_velocity": self.last_world_velocity.clone(),
            "applied_yaw_rate": self.last_yaw_rate.clone(),
            "collision": collision,
            "dynamic_collision": dynamic_collision,
            "out_of_bounds": out_of_bounds,
            "finite": finite,
            "max_contact_force_n": maximum_contact,
            "timing_step": timing,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.depth is not None:
            self.depth.close()
        for monitor in self.monitors:
            monitor.close()
        if self.drone is not None:
            from omni_drones.robots import RobotBase

            RobotBase._robots.pop(self.drone.name, None)
            RobotBase._envs_positions = None
        self.controller = None
        self.drone = None
        gc.collect()
        if self.sim is not None:
            self.sim.stop()
            self.sim.clear_all_callbacks()
            self.sim.clear_instance()

