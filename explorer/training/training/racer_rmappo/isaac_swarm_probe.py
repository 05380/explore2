"""One native physics owner for a small swarm, initially control diagnostics only.

Create SimulationApp before this class. Optional fixed cameras share render
cycles; map fusion/policy/task allocation belong to the caller. All drone forces
are applied before ONE world step.
"""
from __future__ import annotations
import gc
import math
import numpy as np
import torch
from .physics_timing import PhysicsTimingAudit
from .isaac_single_env import quaternion_yaw_wxyz


def reference_batch(trajectories, drone_ids, time_s, limits, lower, upper):
    """Validate the whole command set before applying any motor force."""
    if set(trajectories)!=set(drone_ids) or len(drone_ids)!=len(set(drone_ids)):
        raise ValueError('every registered drone needs exactly one trajectory')
    refs=[]
    for name in drone_ids:
        t=trajectories[name]
        if t.drone_id!=name:raise ValueError('trajectory owner mismatch')
        r=t.sample(time_s)
        values=np.r_[r.position,r.velocity,r.acceleration,r.yaw,r.yaw_rate]
        if not np.isfinite(values).all():raise ValueError('nonfinite reference')
        if (np.linalg.norm(r.velocity)>limits.speed+1e-6 or r.velocity[2]>limits.ascent+1e-6
            or -r.velocity[2]>limits.descent+1e-6 or np.linalg.norm(r.acceleration)>limits.acceleration+1e-6
            or abs(r.yaw_rate)>limits.yaw_rate+1e-6):raise ValueError('reference exceeds vehicle limits')
        if np.any(r.position<lower) or np.any(r.position>upper):raise ValueError('reference outside bounds')
        refs.append(r)
    return refs


class IsaacSharedSwarmProbe:
    def __init__(self,cfg,limits,spawn_positions,*,enable_depth=False,obstacles=()):
        from omni.isaac.core.simulation_context import SimulationContext
        from omni.isaac.core.utils.stage import get_current_stage
        from .flight_model import create_drone, create_controller, local_collision_size
        from pxr import Gf,Usd,UsdGeom,UsdPhysics,PhysxSchema,UsdLux
        from .contact_monitor import IsaacContactMonitor
        positions=np.asarray(spawn_positions,dtype=float)
        if positions.ndim!=2 or positions.shape[1]!=3 or len(positions)<2 or not np.isfinite(positions).all():
            raise ValueError('finite N by 3 spawn positions required, N >= 2')
        self.ids=tuple(f'drone_{i}' for i in range(len(positions)))
        self.depth=None;self.obstacles=list(obstacles);self.fixture_geometry=[]
        self.cfg=cfg;self.limits=limits;self._closed=False;self.monitors=[];self.drone=None;self.controller=None
        self.physics_dt=float(cfg['sim']['physics_dt']);self.substeps=int(cfg['control']['physics_steps_per_action'])
        self.device=torch.device(cfg['sim']['device']);self.lower=np.array(cfg['scene']['flight_bounds_min_m'])
        self.upper=np.array(cfg['scene']['flight_bounds_max_m']);self.threshold=float(cfg['collision']['contact_force_threshold_n'])
        self.sim=SimulationContext(stage_units_in_meters=1.,physics_dt=self.physics_dt,
            rendering_dt=float(cfg['sim']['rendering_dt']),sim_params=dict(cfg['sim']['params']),
            backend='torch',device=str(self.device))
        try:
            stage=get_current_stage()
            ground=UsdGeom.Cube.Define(stage,'/World/defaultGroundPlane');ground.CreateSizeAttr(1.)
            ground.AddTranslateOp().Set(Gf.Vec3d(0,0,-.05));ground.AddScaleOp().Set(Gf.Vec3d(30,30,.1))
            UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
            gb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(ground.GetPrim()).ComputeAlignedRange()
            ground_size=np.array(gb.GetSize());ground_center=np.array((gb.GetMin()+gb.GetMax())*.5)
            self.ground_geometry=dict(center_m=ground_center.tolist(),size_m=ground_size.tolist(),top_z_m=float(gb.GetMax()[2]),
                verified=bool(np.allclose(ground_size,[30,30,.1],atol=1e-6) and np.allclose(ground_center,[0,0,-.05],atol=1e-6)
                    and UsdPhysics.CollisionAPI(ground.GetPrim()).GetCollisionEnabledAttr().Get()))
            if not self.ground_geometry['verified']:raise RuntimeError('native ground geometry mismatch')
            light=UsdLux.DistantLight.Define(stage,'/World/SharedProbeLight');light.CreateIntensityAttr(3000.)
            names=set()
            for obstacle in self.obstacles:
                name=obstacle['name'];position=np.asarray(obstacle['position_m'],dtype=float);size=np.asarray(obstacle['size_m'],dtype=float)
                if (not name or name in names or '/' in name or obstacle.get('shape','box')!='box' or position.shape!=(3,) or size.shape!=(3,)
                    or not np.isfinite(np.r_[position,size]).all() or np.any(size<=0)):raise ValueError('invalid diagnostic box fixture')
                names.add(name)
                cube=UsdGeom.Cube.Define(stage,'/World/SharedFixtures/'+name);cube.CreateSizeAttr(1.)
                cube.AddTranslateOp().Set(Gf.Vec3d(*position));cube.AddScaleOp().Set(Gf.Vec3d(*size))
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                bound=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(cube.GetPrim()).ComputeAlignedRange()
                actual_size=np.array(bound.GetSize());actual_position=np.array((bound.GetMin()+bound.GetMax())*.5)
                verified=bool(np.allclose(actual_size,size,atol=1e-6) and np.allclose(actual_position,position,atol=1e-6)
                    and UsdPhysics.CollisionAPI(cube.GetPrim()).GetCollisionEnabledAttr().Get())
                self.fixture_geometry.append(dict(name=name,size_m=actual_size.tolist(),position_m=actual_position.tolist(),verified=verified))
                if not verified:raise RuntimeError('native box fixture geometry mismatch')
            self.drone=create_drone(cfg)
            self.paths=[f'/World/envs/env_0/{self.drone.name}_{i}' for i in range(len(self.ids))]
            self.spawn=torch.tensor(positions,dtype=torch.float32,device=self.device).reshape(1,-1,3)
            self.orientation=torch.zeros((1,len(self.ids),4),device=self.device);self.orientation[...,0]=1.
            self.drone.spawn(translations=self.spawn.reshape(-1,3),prim_paths=self.paths)
            self.collision_geometry=[]
            for name,path in zip(self.ids,self.paths):
                for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                cube=UsdGeom.Cube.Define(stage,path+'/base_link/VehicleCollisionEnvelope');cube.CreateSizeAttr(1.)
                cube.AddScaleOp().Set(Gf.Vec3d(*local_collision_size(self.drone,limits.dimensions_m)));cube.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr().Set(True)
                pc=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim());pc.CreateContactOffsetAttr().Set(.02);pc.CreateRestOffsetAttr().Set(0.)
                enabled=[p for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
                box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],useExtentsHint=False,ignoreVisibility=True).ComputeRelativeBound(cube.GetPrim(),stage.GetPrimAtPath(path+'/base_link')).ComputeAlignedRange()
                scale=float(getattr(self.drone,'geometry_scale',1.0))
                size=np.array(box.GetSize())*scale;center=np.array((box.GetMin()+box.GetMax())*.5)*scale
                verified=len(enabled)==1 and np.allclose(size,limits.dimensions_m,atol=1e-4) and np.linalg.norm(center)<1e-6
                self.collision_geometry.append(dict(drone_id=name,verified=bool(verified),size_m=size.tolist(),center_m=center.tolist(),enabled_colliders=[str(p.GetPath()) for p in enabled]))
                if not verified:raise RuntimeError('swarm collider geometry differs from vehicle envelope')
                self.monitors.append(IsaacContactMonitor(stage,path,self.physics_dt))
            if enable_depth:
                from .shared_depth import SharedDepthCameras
                self.depth=SharedDepthCameras(cfg['camera'],dict(zip(self.ids,[p+'/base_link' for p in self.paths])),
                    self.sim,self.render_frame,lambda:self.timing.snapshot())
            self.sim.reset();self.drone.initialize(track_contact_forces=True)
            if tuple(self.drone.shape)!=(1,len(self.ids)) or list(self.drone.prim_paths)!=self.paths:
                raise RuntimeError('native articulation count/order mismatch')
            self.controller=create_controller(cfg,self.drone)
            self.timing=PhysicsTimingAudit(self.physics_dt,self.substeps)
            self.sim.add_physics_callback('racer_shared_swarm_clock',self.timing.on_physics_step)
            if self.depth is not None:self.depth.initialize()
            self.per_drone_controller_updates=dict.fromkeys(self.ids,0)
            self.reset()
        except BaseException:
            self.close();raise

    def render_frame(self):
        self.timing.render_only(self.sim.render)

    def reset(self):
        """Reset the entire swarm together; the shared world clock stays monotonic."""
        self.drone._reset_idx(torch.tensor([0],device=self.device),train=False)
        self.controller.reset()  # 2026-10-16: clear all agents' PID state in this shared world.
        self.drone.set_world_poses(self.spawn,self.orientation)
        self.drone.set_velocities(torch.zeros(1,len(self.ids),6,device=self.device))
        self.sim._physics_sim_view.flush()
        for m in self.monitors:m.clear()
        return self.state()

    def state(self):
        return self.drone.get_state(check_nan=False,env_frame=False)[...,:13].reshape(len(self.ids),13)

    def step_trajectories(self,trajectories):
        """Track jointly certified commitments; caller owns certification/lifetime.

        The physics auditor counts batch controller calls, while per-drone
        counts expose that every drone was controlled on every common tick.
        """
        before=self.timing.snapshot()
        schedule=[reference_batch(trajectories,self.ids,self.timing.physics_time_s+(i+1)*self.physics_dt,
            self.limits,self.lower,self.upper) for i in range(self.substeps)]
        state=self.state();rows=[]
        for refs in schedule:
            previous=state.clone()
            tensors=[torch.as_tensor(np.stack([getattr(r,k) for r in refs]),dtype=torch.float32,device=self.device)
                for k in ('position','velocity','acceleration','yaw')]
            rotor=self.controller(state,target_pos=tensors[0],target_vel=tensors[1],target_acc=tensors[2],target_yaw=tensors[3],
                                  target_yaw_rate=torch.as_tensor([r.yaw_rate for r in refs],device=self.device,dtype=torch.float32))
            if not torch.isfinite(rotor).all():raise RuntimeError('nonfinite rotor command')
            # Both articulated drones receive forces before advancing the world.
            self.drone.apply_action(rotor.reshape(1,len(self.ids),-1))
            self.timing.controller_updates+=1;self.timing.force_applications+=1
            for name in self.ids:self.per_drone_controller_updates[name]+=1
            for m in self.monitors:m.clear()
            self.sim.step(render=False)
            state=self.state();array=state.detach().cpu().numpy();prev=previous.detach().cpu().numpy()
            yaw=quaternion_yaw_wxyz(state[:,3:7]);prev_yaw=quaternion_yaw_wxyz(previous[:,3:7])
            rates=(torch.atan2(torch.sin(yaw-prev_yaw),torch.cos(yaw-prev_yaw))/self.physics_dt).cpu().numpy()
            agents=[]
            for i,(name,m,ref) in enumerate(zip(self.ids,self.monitors,refs)):
                forces=m.forces_n();touching=m.touching_bodies();p=array[i,:3];v=array[i,7:10]
                obstacle_gap=min([float(p[2]-self.limits.radius)]+[float(np.linalg.norm(np.maximum(np.abs(p-np.asarray(o['position_m']))-np.asarray(o['size_m'])/2,0))-self.limits.radius) for o in self.obstacles])
                agents.append(dict(drone_id=name,position_m=p.tolist(),orientation_wxyz=array[i,3:7].tolist(),velocity_mps=v.tolist(),
                    acceleration_mps2=float(np.linalg.norm(v-prev[i,7:10])/self.physics_dt),yaw_rate_rps=float(rates[i]),
                    tracking_error_m=float(np.linalg.norm(p-ref.position)),reference_position_m=ref.position.tolist(),
                    finite=bool(np.isfinite(array[i]).all()),collision=bool(touching) or max(forces.values())>self.threshold,
                    max_contact_force_n=max(forces.values()),contact_geometry_bodies=list(touching),
                    out_of_bounds=bool(np.any(p<self.lower) or np.any(p>self.upper)),
                    ground_surface_gap_lower_bound_m=float(p[2]-self.limits.radius),obstacle_surface_gap_lower_bound_m=obstacle_gap))
            gaps=[float(np.linalg.norm(array[i,:3]-array[j,:3])-2*self.limits.radius)
                for i in range(len(self.ids)) for j in range(i+1,len(self.ids))]
            row=dict(time_s=self.timing.physics_time_s,agents=agents,min_peer_surface_gap_lower_bound_m=min(gaps));rows.append(row)
            if (any(not a['finite'] or a['collision'] or a['out_of_bounds'] or a['tracking_error_m']>.15
                or a['obstacle_surface_gap_lower_bound_m']<self.limits.obstacle_gap for a in agents)
                or min(gaps)<self.limits.peer_gap):
                raise RuntimeError('shared native safety check failed: '+str(row))
        return dict(timing=self.timing.verify_action(before),substeps=rows)

    def close(self):
        if self._closed:return
        self._closed=True
        camera_error=None
        if self.depth is not None:
            try:self.depth.close()
            except Exception as error:camera_error=error
            self.depth=None
        for m in self.monitors:m.close()
        self.monitors.clear()
        if self.drone is not None:
            from omni_drones.robots import RobotBase
            RobotBase._robots.pop(self.drone.name,None)
        self.controller=None;self.drone=None;gc.collect()
        if self.sim is not None:
            self.sim.stop();self.sim.clear_all_callbacks();self.sim.clear_instance();self.sim=None
        if camera_error is not None:raise camera_error
