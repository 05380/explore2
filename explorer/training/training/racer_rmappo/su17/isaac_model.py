"""2026-10-16: SU17 force/motor model adapted to the locked Isaac 2023.1 API.

The base-link mass/inertia, rotor geometry, first-order motor response, drag
and aggregated wrench match the 1v1 frozen model. Mapping retains its own
collision envelope and fixed D455M camera, expressed in metres.
"""
from pathlib import Path

import torch
from functorch import vmap
from tensordict import TensorDict
from omni.isaac.core.utils.prims import create_prim
from omni_drones.robots.drone.multirotor import MultirotorBase
from omni_drones.robots.robot import ASSET_PATH
from omni_drones.utils.torch import quat_rotate, quat_rotate_inverse

from .rotor_group import RotorGroup


class SU17Mapping(MultirotorBase):
    geometry_scale = 0.16 / 0.255539
    usd_path = ASSET_PATH + "/usd/iris.usd"
    param_path = str(Path(__file__).with_name("parameters.yaml"))

    def _create_prim(self, prim_path, translation, orientation):
        from pxr import Gf, UsdPhysics
        from omni.isaac.core.utils.stage import get_current_stage
        prim = create_prim(prim_path, usd_path=self.usd_path, translation=translation,
                           orientation=orientation, scale=(self.geometry_scale,) * 3)
        # Author before SimulationContext.reset builds the PhysX articulation.
        # A tensor-only mass update after reset leaves Isaac 2023.1's first
        # integration tick using the Iris mass, producing a launch impulse.
        body = get_current_stage().GetPrimAtPath(prim_path + "/base_link")
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr().Set(float(self.params["mass"]))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[
            float(self.params["inertia"][key]) for key in ("xx", "yy", "zz")]))
        return prim

    def initialize(self, prim_paths_expr=None, track_contact_forces=False):
        super().initialize(prim_paths_expr=prim_paths_expr, track_contact_forces=track_contact_forces)
        # 2026-10-16: the old OmniDrones initializer neither writes SU17 body
        # properties nor supports physical motor time constants; replace both.
        self.masses = torch.full_like(self.base_link.get_masses(), float(self.params["mass"]))
        self.base_link.set_masses(self.masses)
        diagonal = torch.tensor([self.params["inertia"][key] for key in ("xx", "yy", "zz")], device=self.device)
        self.inertias = diagonal.expand(*self.shape, 3).clone()
        self.base_link.set_inertias(torch.diag_embed(self.inertias).flatten(-2))
        self.gravity = self.masses * 9.81
        self.MASS_0 = self.masses[0].clone()
        self.INERTIA_0 = self.inertias[0].clone()
        config = self.params["rotor_configuration"]
        self.rotors = RotorGroup(config, dt=self.dt).to(self.device)
        rotor_params = TensorDict(dict(self.rotors.named_parameters()), batch_size=[], device=self.device)
        self.KF_0, self.KM_0 = rotor_params["KF"].clone(), rotor_params["KM"].clone()
        self.rotor_params = rotor_params.expand(self.shape).clone()
        for name in ("KF", "KM", "tau_up", "tau_down", "throttle", "directions"):
            setattr(self, name, self.rotor_params[name])
        self.THRUST2WEIGHT_0 = self.KF_0 / (self.MASS_0 * 9.81)
        self.FORCE2MOMENT_0 = torch.broadcast_to(self.KF_0 / self.KM_0, self.THRUST2WEIGHT_0.shape)
        self.drag_coef = torch.full((*self.shape, 1), float(self.params["drag_coef"]), device=self.device)
        angles = torch.tensor(config["rotor_angles"], device=self.device)
        arms = torch.tensor(config["arm_lengths"], device=self.device)
        self.rotor_positions_body = torch.stack((arms * angles.cos(), arms * angles.sin(), torch.zeros_like(arms)), -1)

    def apply_action(self, actions):
        # 2026-10-16: same force path as 1v1; never set rigid-body velocity/pose
        # during flight. All rotor forces and drag are applied once to base_link.
        previous = self.throttle.clone()
        thrusts, moments = vmap(vmap(self.rotors, randomness="different"), randomness="same")(
            actions.expand(*self.shape, self.num_rotors), self.rotor_params)
        self.thrusts.zero_()
        self.thrusts[..., 2] = thrusts
        if self.rotor_joint_indices is not None:
            self._view.set_joint_velocities((self.throttle * self.directions * self.MAX_ROT_VEL).reshape(-1, self.num_rotors),
                                            joint_indices=self.rotor_joint_indices)
        self.forces.zero_()
        if self.n > 1:
            self.forces[:] += vmap(self.downwash)(self.pos, self.pos, quat_rotate(self.rot, self.thrusts.sum(-2)), kz=0.3).sum(-2)
        self.forces[:] -= (self.drag_coef * self.masses) * self.vel[..., :3]
        positions = self.rotor_positions_body.reshape((1,) * len(self.shape) + (self.num_rotors, 3)).expand_as(self.thrusts)
        force = self.thrusts.sum(-2) + quat_rotate_inverse(self.rot, self.forces)
        torque = torch.cross(positions, self.thrusts, dim=-1).sum(-2)
        torque[..., 2] += moments.sum(-1)
        self.torques.copy_(torque)
        self.base_link.apply_forces_and_torques_at_pos(force.reshape(-1, 3), torque.reshape(-1, 3), is_global=False)
        self.throttle_difference[:] = torch.norm(self.throttle - previous, dim=-1)
        return self.throttle.sum(-1)

    def dynamics_readback(self):
        return {"model": "su17", "mass_kg": self.base_link.get_masses().detach().cpu().tolist(),
                "inertia_kg_m2": self.base_link.get_inertias().detach().cpu().tolist(),
                "motor_tau_up_s": self.tau_up.detach().cpu().tolist(),
                "motor_tau_down_s": self.tau_down.detach().cpu().tolist(),
                "drag_coef": self.drag_coef.detach().cpu().tolist()}
