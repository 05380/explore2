"""Single Kit process, cloned independent worlds, batched PhysX/control/depth.

Batched trajectory execution supports the bounded joint-reset PPO diagnostic.
Map/reward/termination stay separate for every env_id; asynchronous reset remains
a separate integration task.
"""
import gc
import numpy as np
import torch
from .physics_timing import PhysicsTimingAudit
from .shared_depth import SharedDepthCameras
from .native_trajectory import within_flight_bounds


class IsaacVectorProbe:
    def __init__(self, cfg, limits, num_envs, *, spacing_m=50.):
        from omni.isaac.core.simulation_context import SimulationContext
        from omni.isaac.core.utils.stage import get_current_stage
        from omni.isaac.cloner import GridCloner
        from .flight_model import create_drone, create_controller, local_collision_size
        from omni_drones.robots import RobotBase
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
        from .contact_monitor import IsaacContactMonitor
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError('positive num_envs required')
        if spacing_m < max(cfg['scene']['size_m'][:2])+2*cfg['camera']['max_depth_m']:
            raise ValueError('world spacing must isolate all camera ranges')
        self.n = num_envs
        self.cfg = cfg
        self.limits = limits
        self.device = torch.device(cfg['sim']['device'])
        self.sim = None
        self.depth = None
        self.drone = None
        self.monitors = []
        self._closed = False
        self.timing = PhysicsTimingAudit(cfg['sim']['physics_dt'], cfg['control']['physics_steps_per_action'])
        self.ids = tuple(f'env_{i}' for i in range(num_envs))
        self.sim = SimulationContext(stage_units_in_meters=1., physics_dt=cfg['sim']['physics_dt'],
            rendering_dt=cfg['sim']['rendering_dt'], sim_params=dict(cfg['sim']['params']),
            backend='torch', device=str(self.device))
        try:
            stage = get_current_stage()
            cloner = GridCloner(spacing=spacing_m)
            cloner.define_base_env('/World/envs')
            template = '/World/envs/env_0'
            UsdGeom.Xform.Define(stage, template)

            def obstacle(path, position, size, shape='box'):
                if shape == 'box':
                    prim = UsdGeom.Cube.Define(stage, path)
                    prim.CreateSizeAttr(1.)
                elif shape == 'sphere':
                    prim = UsdGeom.Sphere.Define(stage, path)
                    prim.CreateRadiusAttr(.5)
                elif shape == 'cylinder':
                    prim = UsdGeom.Cylinder.Define(stage, path)
                    prim.CreateRadiusAttr(.5)
                    prim.CreateHeightAttr(1.)
                    prim.CreateAxisAttr('Z')
                else:
                    raise ValueError('unsupported scene shape')
                prim.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in position]))
                prim.AddScaleOp().Set(Gf.Vec3d(*[float(x) for x in size]))
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
                return prim

            obstacle(template+'/Ground', [0.,0.,-.05], [*cfg['scene']['size_m'][:2], .1])
            world_obstacles=cfg['scene'].get('world_obstacles')
            if world_obstacles is not None:
                if (not isinstance(world_obstacles,list) or len(world_obstacles)!=num_envs or
                    any(not isinstance(items,list) for items in world_obstacles)):
                    raise ValueError('world_obstacles must provide one primitive list per environment')
            else:
                for item in cfg['scene']['obstacles']:
                    obstacle(template+'/Scene/'+item['name'], item['position_m'], item['size_m'], item.get('shape','box'))
            self.drone = create_drone(cfg)
            drone_path = template+'/'+self.drone.name+'_0'
            self.drone.spawn(translations=[cfg['scene']['spawn_position_m']], prim_paths=[drone_path])
            for prim in Usd.PrimRange(stage.GetPrimAtPath(drone_path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            proxy = obstacle(drone_path+'/base_link/VehicleCollisionEnvelope', [0.,0.,0.], local_collision_size(self.drone, limits.dimensions_m))
            proxy.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(proxy.GetPrim())
            pc.CreateContactOffsetAttr().Set(.02)
            pc.CreateRestOffsetAttr().Set(0.)
            self.env_paths = cloner.generate_paths('/World/envs/env', num_envs)
            origins = cloner.clone(source_prim_path=template, prim_paths=self.env_paths, replicate_physics=False, copy_from_source=True)
            if world_obstacles is not None:
                for path,items in zip(self.env_paths,world_obstacles):
                    if len({item['name'] for item in items})!=len(items):
                        raise ValueError('primitive names must be unique within each world')
                    for item in items:
                        obstacle(path+'/Scene/'+item['name'],item['position_m'],item['size_m'],item.get('shape','box'))
            self.world_obstacle_counts=[len(items) for items in world_obstacles] if world_obstacles is not None else [len(cfg['scene']['obstacles'])]*num_envs
            self.origins = torch.tensor(origins, dtype=torch.float32, device=self.device)
            RobotBase._envs_positions = self.origins[:, None, :]
            self.paths = [p+'/'+self.drone.name+'_0' for p in self.env_paths]
            self.collision_geometry_checks=[]
            for path in self.paths:
                enabled=[prim for prim in Usd.PrimRange(stage.GetPrimAtPath(path)) if prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
                if len(enabled)!=1:raise RuntimeError('each world must use exactly one user-sized collision envelope')
                box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],useExtentsHint=False,ignoreVisibility=True).ComputeRelativeBound(
                    enabled[0],stage.GetPrimAtPath(path+'/base_link')).ComputeAlignedRange()
                scale=float(getattr(self.drone,'geometry_scale',1.0))
                size=np.asarray(box.GetSize())*scale;center=np.asarray((box.GetMin()+box.GetMax())*.5)*scale
                valid=bool(np.allclose(size,limits.dimensions_m,atol=1e-4) and np.linalg.norm(center)<1e-6)
                self.collision_geometry_checks.append(dict(path=str(enabled[0].GetPath()),size_m=size.tolist(),center_m=center.tolist(),passed=valid))
                if not valid:raise RuntimeError('cloned collision envelope dimensions mismatch')
            cloner.filter_collisions(self.sim.get_physics_context().prim_path, '/World/IndependentCollisions',
                                     prim_paths=self.env_paths, global_paths=[])
            self.monitors = [IsaacContactMonitor(stage, p, cfg['sim']['physics_dt']) for p in self.paths]
            self.depth = SharedDepthCameras(cfg['camera'], dict(zip(self.ids, [p+'/base_link' for p in self.paths])),
                self.sim, self.render_frame, self.timing.snapshot)
            self.sim.reset()
            self.drone.initialize(track_contact_forces=True)
            if tuple(self.drone.shape) != (num_envs, 1) or self.drone.prim_paths != self.paths:
                raise RuntimeError('cloned articulation order or shape mismatch')
            self.controller = create_controller(cfg, self.drone)
            self.sim.add_physics_callback('racer_vector_clock', self.timing.on_physics_step)
            self.spawn = torch.tensor(cfg['scene']['spawn_position_m'], device=self.device, dtype=torch.float32).expand(num_envs,3)
            self.depth.initialize()
            self.reset_indices(list(range(num_envs)))
        except BaseException:
            self.close()
            raise

    def render_frame(self):
        self.timing.render_only(self.sim.render)

    def state(self, *, local=False):
        state = self.drone.get_state(check_nan=False, env_frame=False)[...,:13].reshape(self.n,13).clone()
        if local:
            state[:,:3] -= self.origins
        return state

    def reset_indices(self, ids):
        idx = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if idx.ndim != 1 or len(idx) != len(torch.unique(idx)) or torch.any((idx < 0) | (idx >= self.n)):
            raise ValueError('unique in-range environment ids required')
        self.drone._reset_idx(idx, train=False)
        self.controller.reset(idx)  # 2026-10-16: reset PID only in selected worlds.
        q = torch.zeros((len(idx),1,4), device=self.device)
        q[...,0] = 1.
        self.drone.set_world_poses((self.spawn[idx]+self.origins[idx])[:,None,:], q, env_indices=idx)
        self.drone.set_velocities(torch.zeros((len(idx),1,6), device=self.device), env_indices=idx)
        self.sim._physics_sim_view.flush()
        for i in ids:
            self.monitors[i].clear()

    def step_hover(self):
        """Batch all controllers/forces before each single shared PhysX tick."""
        before = self.timing.snapshot()
        max_error = 0.
        for _ in range(self.timing.substeps):
            state = self.state()
            target = self.spawn+self.origins
            rotors = self.controller(state, target_pos=target, target_vel=torch.zeros_like(target),
                target_acc=torch.zeros_like(target), target_yaw=torch.zeros((self.n,1),device=self.device))
            if not torch.isfinite(rotors).all():
                raise RuntimeError('nonfinite controller output')
            self.drone.apply_action(rotors[:,None,:])
            self.timing.controller_updates += 1
            self.timing.force_applications += 1
            for m in self.monitors:
                m.clear()
            self.sim.step(render=False)
            local = self.state(local=True)
            max_error = max(max_error, float(torch.linalg.vector_norm(local[:,:3]-self.spawn,dim=1).max()))
            if not torch.isfinite(local).all() or max_error > .15:
                raise RuntimeError('vector hover tracking failed')
            if any(m.touching_bodies() or max(m.forces_n().values()) > self.cfg['collision']['contact_force_threshold_n'] for m in self.monitors):
                raise RuntimeError('vector hover collision')
        self.timing.verify_action(before)
        return max_error

    @property
    def physics_dt(self):return self.timing.dt

    @property
    def control_hz(self):return 1./(self.timing.dt*self.timing.substeps)

    def telemetry_batch(self):
        values=self.state(local=True).detach().cpu().numpy();rows=[]
        lo=np.asarray(self.cfg['scene']['flight_bounds_min_m']);hi=np.asarray(self.cfg['scene']['flight_bounds_max_m'])
        for i,s in enumerate(values):
            w,x,y,z=map(float,s[3:7]);forces=self.monitors[i].forces_n();touching=sorted(self.monitors[i].touching_bodies())
            maximum=max(forces.values(),default=0.)
            rows.append(dict(position_m=s[:3].tolist(),orientation_wxyz=s[3:7].tolist(),linear_velocity_mps=s[7:10].tolist(),
                angular_velocity_rps=s[10:13].tolist(),speed_mps=float(np.linalg.norm(s[7:10])),
                yaw_rad=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),up_z=1-2*(x*x+y*y),
                contact_body_forces_n=forces,touching_bodies=touching,max_contact_force_n=maximum,
                collision=bool(touching or maximum>self.cfg['collision']['contact_force_threshold_n']),
                out_of_bounds=bool(np.any((s[:3]<lo)|(s[:3]>hi))),finite=bool(np.isfinite(s).all() and all(np.isfinite(v) for v in forces.values()))))
        return rows

    def step_trajectories(self,trajectories):
        """One shared physical interval, N independently certified LOCAL trajectories."""
        if len(trajectories)!=self.n or any(t is None for t in trajectories):raise ValueError('one certified trajectory per world required')
        before=self.timing.snapshot();limits=self.limits
        references=[[t.sample(self.timing.physics_time_s+(j+1)*self.physics_dt) for t in trajectories] for j in range(self.timing.substeps)]
        lo=np.asarray(self.cfg['scene']['flight_bounds_min_m']);hi=np.asarray(self.cfg['scene']['flight_bounds_max_m'])
        for refs in references:
            for world,ref in enumerate(refs):
                if not np.isfinite([*ref.position,*ref.velocity,*ref.acceleration,ref.yaw,ref.yaw_rate]).all():raise ValueError('nonfinite trajectory reference')
                if (np.linalg.norm(ref.velocity)>limits.speed+1e-6 or ref.velocity[2]>limits.ascent+1e-6 or -ref.velocity[2]>limits.descent+1e-6
                    or np.linalg.norm(ref.acceleration)>limits.acceleration+1e-6 or abs(ref.yaw_rate)>limits.yaw_rate+1e-6):raise ValueError('trajectory reference exceeds vehicle limits')
                if not within_flight_bounds(ref.position,(lo,hi)):
                    raise ValueError(f'trajectory outside local flight bounds: world={world}, position={ref.position.tolist()}, bounds={[lo.tolist(),hi.tolist()]}')
        subs=[[] for _ in range(self.n)];collision=[False]*self.n;oob=[False]*self.n;finite=[True]*self.n
        forces=[{} for _ in range(self.n)];touching=[set() for _ in range(self.n)]
        previous=self.telemetry_batch()
        for refs in references:
            tensor=lambda a:torch.as_tensor(np.asarray(a),device=self.device,dtype=torch.float32)
            position=tensor([r.position for r in refs])+self.origins
            rotors=self.controller(self.state(),target_pos=position,target_vel=tensor([r.velocity for r in refs]),
                target_acc=tensor([r.acceleration for r in refs]),target_yaw=tensor([[r.yaw] for r in refs]),
                target_yaw_rate=tensor([[r.yaw_rate] for r in refs]))
            if not torch.isfinite(rotors).all():raise RuntimeError('nonfinite vector controller output')
            self.drone.apply_action(rotors[:,None,:]);self.timing.controller_updates+=1;self.timing.force_applications+=1
            for m in self.monitors:m.clear()
            self.sim.step(render=False);rows=self.telemetry_batch()
            for i,(row,old,ref) in enumerate(zip(rows,previous,refs)):
                collision[i]|=row['collision'];oob[i]|=row['out_of_bounds'];finite[i]&=row['finite']
                for name,f in row['contact_body_forces_n'].items():forces[i][name]=max(forces[i].get(name,0.),f)
                touching[i].update(row['touching_bodies']);delta=row['yaw_rad']-old['yaw_rad']
                subs[i].append(dict(time_s=self.timing.physics_time_s,position_m=row['position_m'],velocity_mps=row['linear_velocity_mps'],
                    acceleration_mps2=float(np.linalg.norm(np.asarray(row['linear_velocity_mps'])-old['linear_velocity_mps'])/self.physics_dt),
                    yaw_rate_rps=float(np.arctan2(np.sin(delta),np.cos(delta))/self.physics_dt),
                    tracking_error_m=float(np.linalg.norm(np.asarray(row['position_m'])-ref.position))))
            previous=rows
        timing=self.timing.verify_action(before)
        for i,(row,ref) in enumerate(zip(rows,references[-1])):
            row.update(collision=collision[i],out_of_bounds=oob[i],finite=finite[i],contact_body_forces_n=forces[i],
                touching_bodies=sorted(touching[i]),max_contact_force_n=max(forces[i].values(),default=0.),substeps=subs[i],
                timing_step=timing,physics_time_s=self.timing.physics_time_s,reference_position_m=ref.position.tolist(),
                reference_velocity_mps=ref.velocity.tolist(),reference_acceleration_mps2=ref.acceleration.tolist(),reference_yaw_rad=ref.yaw)
        return rows

    def synchronize_joint_reset(self):
        """All worlds reset together; account for one controlled Fabric sync tick.

        Does not claim safe asynchronous per-world sensor reset.
        """
        self.reset_indices(list(range(self.n)))
        self.step_hover()
        self.timing.reset_sync_steps+=self.timing.substeps
        ids=torch.arange(self.n,device=self.device)
        self.drone.set_velocities(torch.zeros((self.n,1,6),device=self.device),env_indices=ids)
        self.sim._physics_sim_view.flush()
        return self.telemetry_batch()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.depth is not None:
            self.depth.close()
        for m in self.monitors:
            m.close()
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
