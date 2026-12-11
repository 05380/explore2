# 【2026-10-08 控制器合并】按用户要求把 controllers/ 收成“一个 py + 一个 yaml”：本文件现在包含飞控基类 ControllerBase、
# 混控矩阵函数 compute_parameters（原在 lee_position_controller.py）和 PX4VelocityController；增益 YAML 改放同目录。
# 旧的 controller.py、lee_position_controller.py（Lee/姿态/角速率三个控制器，主线未用）、__init__.py 与 lee_controller_firefly.yaml
# 已 git mv 到 archive/omni_drones/controllers/。控制逻辑与数值未改。本目录不再有 __init__.py，按命名空间包导入：
#   from omni_drones.controllers.px4_velocity_controller import ControllerBase, PX4VelocityController
# 【2026-09-23 注释补充】本文件函数级中文注释于 2026-09-23 补充，未改动任何逻辑。
"""适合大规模并行训练的 PX4 式四旋翼级联控制器。

本模块实现“速度环 → 期望姿态/总推力 → 姿态与角速度内环 → 电机混控”。
它保持了项目高层动作 ``[vx, vy, vz, yaw_rate]`` 与真机 PX4 Offboard
接口之间的语义一致性，但没有在每个环境中运行 PX4 固件，也不包含 uORB、
MAVLink 或 EKF。少量环境的 SITL/HIL 和真机参数对齐应在后续单独完成。
"""

import abc
import math
import os.path as osp
from typing import Dict

import torch
import torch.nn as nn
import yaml
from typing import Any as TensorSpec  # 2026-10-16: annotation only; no TorchRL/Isaac dependency

from .tensor_math import (
    normalize,
    quat_rotate_inverse,
    quaternion_to_euler,
    quaternion_to_rotation_matrix,
)


# 【2026-10-08 控制器合并】以下基类原为 controllers/controller.py，逐字搬入。
class ControllerBase(nn.Module):
    """飞控基类：把策略输出的高层动作（如 [vx,vy,vz,yaw_rate]）转换成机体的归一化电机指令。

    action_spec 为该控制器接受的策略动作规格；REGISTRY 为类名（原名与小写）→ 控制器类，
    MultirotorBase.make 按任务配置 drone_model.controller 的名字从这里取类。
    """

    action_spec: TensorSpec
    REGISTRY: Dict[str, "ControllerBase"] = {}

    @classmethod
    def __init_subclass__(cls, **kwargs):
        """子类定义时自动注册到 REGISTRY，重名报错。"""
        if cls.__name__ in ControllerBase.REGISTRY:
            raise ValueError(f"控制器重名：{cls.__name__}")
        super().__init_subclass__(**kwargs)
        ControllerBase.REGISTRY[cls.__name__] = cls
        ControllerBase.REGISTRY[cls.__name__.lower()] = cls

    @abc.abstractmethod
    def compute(self, *args, **kwargs) -> torch.Tensor:
        """子类实现：由机体状态与目标指令算出电机指令 [..., num_rotors]（范围 [-1,1]）。"""
        ...

    @abc.abstractmethod
    def process_rl_actions(self, actions) -> torch.Tensor:
        """子类实现：把策略原始动作映射成控制器的目标指令（缩放、限幅等）。"""
        ...


# 【2026-10-08 控制器合并】以下函数原为 controllers/lee_position_controller.py 的 compute_parameters，逐字搬入（Lee 控制器本身未用）。
def compute_parameters(
    rotor_config,
    inertia_matrix,
):
    """由旋翼布局计算混控（控制分配）矩阵 mixer [num_rotors, 4]。

    rotor_config：rotor_angles（rad，机体系 x 轴起）、arm_lengths（m）、force_constants、moment_constants、directions（±1）；
    inertia_matrix：diag(Ixx, Iyy, Izz, 1) [4,4]。先构造分配矩阵 A [4,num_rotors]（各桨推力 → 滚转/俯仰/偏航力矩与总推力），
    再取伪逆并右乘惯量，使 mixer @ [角加速度 3, 总推力 1] 直接给出各旋翼推力（N）。
    """
    rotor_angles = torch.as_tensor(rotor_config["rotor_angles"])
    arm_lengths = torch.as_tensor(rotor_config["arm_lengths"])
    force_constants = torch.as_tensor(rotor_config["force_constants"])
    moment_constants = torch.as_tensor(rotor_config["moment_constants"])
    directions = torch.as_tensor(rotor_config["directions"])
    # A 的四行：滚转力臂、俯仰力臂、偏航反扭矩系数（KM/KF·方向）、推力求和
    A = torch.stack(
        [
            torch.sin(rotor_angles) * arm_lengths,
            -torch.cos(rotor_angles) * arm_lengths,
            -directions * moment_constants / force_constants,
            torch.ones_like(rotor_angles),
        ]
    )
    # 最小范数伪逆 Aᵀ(AAᵀ)⁻¹，再乘惯量把角加速度换成力矩
    mixer = A.T @ (A @ A.T).inverse() @ inertia_matrix

    return mixer


class PX4VelocityController(ControllerBase):
    """将批量速度/航向设定转换为各旋翼归一化指令。

    输入：
        root_state: ``[..., 13]``，依次为位置、四元数、世界系线速度和角速度。
        target_vel: ``[..., 3]``，世界坐标系速度设定，单位 m/s。
        target_yaw: ``[..., 1]``，航向角设定，单位 rad。

    输出：
        ``[..., 4]`` 的旋翼指令，范围为 ``[-1, 1]``。随后仍需经过
        :class:`RotorGroup` 的电机响应和 PhysX 六自由度动力学。

    V19 链路：策略动作 [vx, vy, vz, yaw_rate] → 任务环境把 yaw_rate 积分成目标航向 target_yaw、
    速度作为世界系 target_vel → compute → _compute（速度环 → 期望姿态 → 姿态/角速度环 → 混控）
    → 4 维归一化电机指令 → MultirotorBase.apply_action。四元数 wxyz，世界系 z 向上。
    """

    def __init__(self, g: float, uav_params) -> None:
        """读取机型与控制增益，建立批量四旋翼混控参数。

        ``g`` 为重力加速度大小，``uav_params`` 提供质量、惯量和四旋翼布局；
        构造完成后参数被冻结，仅作为仿真飞控计算常量使用。

        增益文件：controllers/px4_velocity_controller_{机型名}.yaml（【2026-10-08】原在 cfg/ 子目录，已上移到同目录），含 velocity_gain [3]、
        acceleration_limit_xy/up/down（m/s^2）、max_tilt_deg、attitude_gain [3]、angular_rate_gain [3]。
        """

        super().__init__()
        # 段落 1：按机型名读取控制增益 YAML
        # 【2026-10-08 控制器合并】增益 YAML 与本文件同目录（原 cfg/ 子目录已撤）
        config_path = osp.join(
            osp.dirname(__file__),
            f"px4_velocity_controller_{uav_params['name']}.yaml",
        )
        with open(config_path, "r", encoding="utf-8") as stream:
            params = yaml.safe_load(stream)

        # 段落 2：速度环比例增益 [3]、质量（kg）、重力向量 [0,0,g]（世界系向上为正，用于比力补偿）
        self.velocity_gain = nn.Parameter(
            torch.as_tensor(params["velocity_gain"]).float()
        )
        self.mass = nn.Parameter(torch.tensor(float(uav_params["mass"])))
        self.gravity_magnitude = abs(float(g))
        self.gravity = nn.Parameter(
            torch.tensor([0.0, 0.0, self.gravity_magnitude])
        )

        # 段落 3：加速度限幅（水平 / 向上 / 向下，m/s^2）与最大倾角（转成 rad）
        self.acceleration_limit_xy = float(params["acceleration_limit_xy"])
        self.acceleration_limit_up = float(params["acceleration_limit_up"])
        self.acceleration_limit_down = float(params["acceleration_limit_down"])
        self.max_tilt_rad = math.radians(float(params["max_tilt_deg"]))

        # 段落 4：混控矩阵 mixer [num_rotors,4]：把 [角加速度 3, 总推力 1] 映射为各旋翼推力（分配矩阵由上面的 compute_parameters 给出）
        rotor_config = uav_params["rotor_configuration"]
        inertia = uav_params["inertia"]
        inertia4 = torch.diag_embed(
            torch.tensor([inertia["xx"], inertia["yy"], inertia["zz"], 1.0])
        )
        self.mixer = nn.Parameter(compute_parameters(rotor_config, inertia4))

        # 段落 5：每个旋翼的最大推力 [num_rotors]（N），用于把推力归一化成 [-1,1] 指令
        force_constants = torch.as_tensor(rotor_config["force_constants"])
        max_rot_vel = torch.as_tensor(rotor_config["max_rotation_velocities"])
        self.max_thrusts = nn.Parameter(max_rot_vel.square() * force_constants)

        # 角速度/姿态增益用“角加速度增益”表示（右乘惯量逆），与原 Lee 控制器约定一致。
        # 段落 6：姿态/角速度增益右乘惯量逆，使输出直接是角加速度（rad/s^2）；整个模块不求梯度
        inertia3_inv = inertia4[:3, :3].inverse()
        self.attitude_gain = nn.Parameter(
            torch.as_tensor(params["attitude_gain"]).float() @ inertia3_inv
        )
        self.angular_rate_gain = nn.Parameter(
            torch.as_tensor(params["angular_rate_gain"]).float() @ inertia3_inv
        )
        self.requires_grad_(False)

    def compute(
        self,
        root_state: torch.Tensor,
        target_pos: torch.Tensor = None,
        target_vel: torch.Tensor = None,
        target_acc: torch.Tensor = None,
        target_yaw: torch.Tensor = None,
        body_rate: bool = False,
        target_yaw_rate: torch.Tensor = None,
    ) -> torch.Tensor:
        """按任意前导批量维度计算四旋翼电机指令。

        root_state [...,13]（pos3 + quat4 wxyz + 世界系线速度 3 + 角速度 3）；target_vel [...,3]（m/s，世界系）；
        target_acc [...,3]（前馈加速度，可省略）；target_yaw [...,1]（rad，省略时保持当前航向）；
        body_rate 表示 root_state 的角速度是否已在机体系。返回 [..., num_rotors] 归一化电机指令。
        """

        del target_pos  # 当前控制器只使用速度设定；保留参数以兼容环境控制器接口。
        # 段落 1：记录批量形状，缺省的速度/加速度设定补零，缺省航向取当前 yaw
        batch_shape = root_state.shape[:-1]
        device = root_state.device
        dtype = root_state.dtype

        if target_vel is None:
            target_vel = torch.zeros(*batch_shape, 3, device=device, dtype=dtype)
        else:
            target_vel = target_vel.expand(batch_shape + (3,))
        if target_acc is None:
            target_acc = torch.zeros(*batch_shape, 3, device=device, dtype=dtype)
        else:
            target_acc = target_acc.expand(batch_shape + (3,))
        if target_yaw is None:
            target_yaw = quaternion_to_euler(root_state[..., 3:7])[..., -1:]
        elif target_yaw.shape[-1] != 1:
            target_yaw = target_yaw.unsqueeze(-1)
        target_yaw = target_yaw.expand(batch_shape + (1,))
        if target_yaw_rate is not None:
            target_yaw_rate = torch.as_tensor(target_yaw_rate, device=device, dtype=dtype)
            if target_yaw_rate.ndim and target_yaw_rate.shape[-1] != 1:
                target_yaw_rate = target_yaw_rate.unsqueeze(-1)
            target_yaw_rate = target_yaw_rate.expand(batch_shape + (1,))

        # 段落 2：展平成 [N,·] 送入核心计算，再恢复批量形状
        commands = self._compute(
            root_state.reshape(-1, 13),
            target_vel.reshape(-1, 3),
            target_acc.reshape(-1, 3),
            target_yaw.reshape(-1, 1),
            body_rate=body_rate,
            target_yaw_rate=None if target_yaw_rate is None else target_yaw_rate.reshape(-1, 1),
        )
        return commands.reshape(*batch_shape, -1)

    def _compute(
        self,
        root_state: torch.Tensor,
        target_vel: torch.Tensor,
        target_acc: torch.Tensor,
        target_yaw: torch.Tensor,
        *,
        body_rate: bool,
        target_yaw_rate: torch.Tensor = None,
    ) -> torch.Tensor:
        """执行展平批量上的速度、姿态和角速度级联控制。

        输入分别为 ``[N,13]`` 根状态、两个 ``[N,3]`` 速度/加速度设定和
        ``[N,1]`` 航向设定；返回 ``[N,4]`` 的归一化旋翼指令。
        ``body_rate`` 指明根状态角速度是否已经位于机体系。

        级联：1) 速度环 a = Kv·(v_ref − v) + a_ff，先限竖直再按倾角限水平；2) 比力 a+g 的方向即期望机体 z 轴，
        与目标航向叉乘得到期望旋转矩阵 R_d；3) 姿态误差 e_R = ½(R_dᵀR − RᵀR_d)ᵛ，角加速度 = −K_R·e_R − K_ω·ω；
        4) 总推力 = m·(比力 · 当前机体 z 轴)；5) mixer 分配到各旋翼并按最大推力归一化到 [-1,1]。
        """

        # 段落 1：拆根状态；角速度若在世界系则用四元数逆旋转到机体系
        _, rotation, velocity, angular_velocity = torch.split(
            root_state, [3, 4, 3, 3], dim=-1
        )
        if not body_rate:
            angular_velocity = quat_rotate_inverse(rotation, angular_velocity)

        # 外环：速度误差得到期望惯性系加速度。先限制竖直分量，再根据当前
        # ``g + a_z`` 计算允许的水平分量，确保下降时实际倾角也不超过配置值。
        # 段落 2：速度环（比例 + 前馈），输出世界系期望加速度 [N,3]
        acceleration = (target_vel - velocity) * self.velocity_gain + target_acc
        acceleration[:, 2] = acceleration[:, 2].clamp(
            -self.acceleration_limit_down,
            self.acceleration_limit_up,
        )
        # 水平加速度上限 = min(配置上限, (g + a_z)·tan(最大倾角))，按比例缩放而不改方向
        acceleration_xy = acceleration[:, :2]
        acceleration_xy_norm = torch.linalg.vector_norm(
            acceleration_xy, dim=-1, keepdim=True
        )
        vertical_specific_force = (
            self.gravity_magnitude + acceleration[:, 2:3]
        ).clamp_min(1e-3)
        tilt_acc_limit = vertical_specific_force * math.tan(self.max_tilt_rad)
        horizontal_limit = torch.minimum(
            torch.full_like(tilt_acc_limit, self.acceleration_limit_xy),
            tilt_acc_limit,
        )
        acceleration[:, :2] = acceleration_xy * torch.clamp(
            horizontal_limit / acceleration_xy_norm.clamp_min(1e-6),
            max=1.0,
        )

        # 加上重力补偿后，合力方向就是期望机体 Z 轴；因此平移加速会自然
        # 产生滚转/俯仰，而不是由策略直接指定姿态。
        # 段落 3：期望姿态：z_d = normalize(a + g)，x 参考 = [cos ψ, sin ψ, 0]，y_d = z_d × x_ref，x_d = y_d × z_d，
        #   列向量拼成期望旋转矩阵 R_d [N,3,3]（机体→世界）
        specific_force = acceleration + self.gravity
        body_z_desired = normalize(specific_force)
        body_x_heading = torch.cat(
            [
                torch.cos(target_yaw),
                torch.sin(target_yaw),
                torch.zeros_like(target_yaw),
            ],
            dim=-1,
        )
        body_y_desired = normalize(
            torch.cross(body_z_desired, body_x_heading, dim=-1)
        )
        body_x_desired = torch.cross(
            body_y_desired, body_z_desired, dim=-1
        )
        rotation_desired = torch.stack(
            [body_x_desired, body_y_desired, body_z_desired], dim=-1
        )

        # 段落 4：姿态环。当前旋转矩阵 R，误差 e_R 取反对称矩阵的 vee 分量 [N,3]；
        #   角加速度指令 = −K_R·e_R − K_ω·ω（增益已含惯量逆）
        rotation_matrix = quaternion_to_rotation_matrix(rotation)
        attitude_error_matrix = 0.5 * (
            torch.bmm(rotation_desired.transpose(-2, -1), rotation_matrix)
            - torch.bmm(rotation_matrix.transpose(-2, -1), rotation_desired)
        )
        attitude_error = torch.stack(
            [
                attitude_error_matrix[:, 2, 1],
                attitude_error_matrix[:, 0, 2],
                attitude_error_matrix[:, 1, 0],
            ],
            dim=-1,
        )
        if target_yaw_rate is None:
            # Preserve the original heading-only path, including its arithmetic.
            angular_acceleration = (
                -attitude_error * self.attitude_gain
                - angular_velocity * self.angular_rate_gain
            )
        else:
            # World vertical rotation is a body XYZ rate when the drone tilts.
            rate_world = torch.cat([torch.zeros_like(target_yaw_rate).expand(-1, 2), target_yaw_rate], dim=-1)
            rate_body = quat_rotate_inverse(rotation, rate_world)
            angular_acceleration = (-attitude_error * self.attitude_gain
                                    + (rate_body - angular_velocity) * self.angular_rate_gain)

        # 段落 5：总推力 = 质量 × 比力在当前机体 z 轴上的投影（N）；[角加速度 3, 推力 1] 经 mixer 得各旋翼推力，
        #   除以最大推力映射到 [0,1] 再线性变换到 [-1,1] 并限幅
        thrust = self.mass * (
            specific_force * rotation_matrix[:, :, 2]
        ).sum(-1, keepdim=True)
        wrench = torch.cat([angular_acceleration, thrust], dim=-1)
        rotor_thrust = (self.mixer @ wrench.T).T
        commands = (rotor_thrust / self.max_thrusts) * 2.0 - 1.0
        return commands.clamp(-1.0, 1.0)

    def process_rl_actions(self, actions: torch.Tensor):
        """拆分高层速度和偏航角速度动作；航向积分由任务环境完成。

        actions [...,4] = [vx, vy, vz, yaw_rate] → 返回 (target_vel [...,3], yaw_rate [...,1])；本函数不做缩放。
        """

        return actions[..., :3], actions[..., 3:4]
