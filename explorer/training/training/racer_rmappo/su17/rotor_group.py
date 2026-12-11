# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# 【2026-09-23 注释补充】本文件函数级中文注释于 2026-09-23 补充，未改动任何逻辑。


"""旋翼组推力、反扭矩与电机一阶响应模型。"""

import torch
import torch.nn as nn


class RotorGroup(nn.Module):
    """把归一化电机指令转换为每个旋翼的推力和反扭矩。

    ``cmds`` 的范围为 ``[-1, 1]``。当配置提供秒单位的
    ``time_constant_up/down`` 时，响应系数按物理步长计算；未提供时继续保留
    原项目的离散插值语义，避免改变其他历史任务。
    """

    def __init__(self, rotor_config, dt: float):
        """由机型 YAML 的 rotor_configuration 构建旋翼组。

        rotor_config 需含 force_constants / moment_constants / max_rotation_velocities / directions（长度均为旋翼数），
        可选 time_constant_up/down（秒）。dt 为物理步长（秒）。所有参数注册为不求梯度的 nn.Parameter，
        便于按环境批量替换（domain randomization 时通过 forward 的 params 传入）。
        """
        super().__init__()
        # 段落 1：读取推力/力矩系数与最大转速，旋翼数由 force_constants 长度决定
        force_constants = torch.as_tensor(rotor_config["force_constants"])
        moment_constants = torch.as_tensor(rotor_config["moment_constants"])
        max_rot_vels = torch.as_tensor(rotor_config["max_rotation_velocities"]).float()
        self.num_rotors = len(force_constants)

        self.dt = dt
        self.noise_scale = 0.002

        # 段落 2：KF/KM = 最大转速^2 × 系数，即满油门时单个旋翼的最大推力 (N) / 最大反扭矩 (N·m)；
        #   throttle 为归一化转速状态 [num_rotors]（0~1）；directions 为旋转方向 ±1
        self.KF = nn.Parameter(max_rot_vels.square() * force_constants)
        self.KM = nn.Parameter(max_rot_vels.square() * moment_constants)
        self.throttle = nn.Parameter(torch.zeros(self.num_rotors))
        self.directions = nn.Parameter(torch.as_tensor(rotor_config["directions"]).float())

        # 段落 3：电机一阶响应时间常数：给了秒单位就按物理离散化，否则沿用旧资产的每步插值比例 0.43
        time_constant_up = rotor_config.get("time_constant_up")
        time_constant_down = rotor_config.get("time_constant_down")
        self.use_physical_time_constants = (
            time_constant_up is not None and time_constant_down is not None
        )
        if self.use_physical_time_constants:
            # tau 保存连续时间的一阶时间常数（秒）；forward 中再离散化。
            tau_up = torch.as_tensor(time_constant_up).float().reshape(-1)
            tau_down = torch.as_tensor(time_constant_down).float().reshape(-1)
            if tau_up.numel() == 1:
                tau_up = tau_up.repeat(self.num_rotors)
            if tau_down.numel() == 1:
                tau_down = tau_down.repeat(self.num_rotors)
            if tau_up.numel() != self.num_rotors or tau_down.numel() != self.num_rotors:
                raise ValueError("电机时间常数必须是标量或与旋翼数量一致的数组。")
            self.tau_up = nn.Parameter(tau_up)
            self.tau_down = nn.Parameter(tau_down)
        else:
            # 历史资产把 tau 当作每一步的插值比例，而不是秒。
            self.tau_up = nn.Parameter(0.43 * torch.ones(self.num_rotors))
            self.tau_down = nn.Parameter(0.43 * torch.ones(self.num_rotors))

        # 段落 4：推力与归一化转速的关系 t = throttle^2（f），反解 f_inv = sqrt；整个模块不参与反传
        self.f = torch.square
        self.f_inv = torch.sqrt

        self.requires_grad_(False)

    def forward(self, cmds: torch.Tensor, params=None):
        """执行一个物理步的电机响应并返回 ``(thrust, yaw_moment)``。

        cmds：归一化电机指令 [..., num_rotors]，范围 [-1,1]；params：可选按环境随机化后的参数字典（KF/KM/throttle/...）。
        返回 thrusts [..., num_rotors]（N，沿旋翼轴向上）与 moments [..., num_rotors]（N·m，绕机体 z 的反扭矩，含方向符号）。
        注意 throttle 是就地更新（add_）的内部状态。
        """

        # 段落 1：选用模块自身参数或外部传入的随机化参数
        if params is None:
            KF = self.KF
            KM = self.KM
            throttle = self.throttle
            directions = self.directions
            tau_up = self.tau_up
            tau_down = self.tau_down
        else:
            KF = params["KF"]
            KM = params["KM"]
            throttle = params["throttle"]
            directions = params["directions"]
            tau_up = params["tau_up"]
            tau_down = params["tau_down"]

        # 段落 2：指令 [-1,1] → [0,1] 推力比例，再开方得到目标归一化转速
        target_throttle = self.f_inv(torch.clamp((cmds + 1) / 2, 0, 1))

        # 段落 3：加速/减速用不同时间常数，一阶滞后跟踪目标转速（就地更新 throttle）
        tau = torch.where(target_throttle > throttle, tau_up, tau_down)
        if self.use_physical_time_constants:
            # 连续模型 dω/dt=(ω_cmd-ω)/tau 的精确零阶保持离散形式。
            response = 1.0 - torch.exp(-float(self.dt) / tau.clamp_min(1e-4))
        else:
            response = torch.clamp(tau, 0, 1)
        throttle.add_(response * (target_throttle - throttle))

        # 段落 4：噪声项被 *0. 关闭；推力 = 转速^2 × KF，反扭矩 = 转速^2 × KM × (-方向)
        noise = torch.randn_like(throttle) * self.noise_scale * 0.
        t = torch.clamp(self.f(throttle) + noise, 0., 1.)
        thrusts = t * KF
        moments = (t * KM) * -directions

        return thrusts, moments
