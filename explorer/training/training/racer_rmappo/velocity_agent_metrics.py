"""All-policy-step agent metrics, including slow reverse hidden by a -0.05 cutoff."""
import torch


class PerAgentVelocityMetrics:
    names = ("mean_body_vx_mps", "slow_reverse_fraction_below_minus_0_005",
             "reverse_fraction_below_minus_0_05", "horizontal_speed_below_0_05_fraction",
             "home_coverage_time_mean", "mean_forward_command_mps", "mean_abs_yaw_rate_rps")

    def __init__(self, agents, device):
        self.agents = int(agents)
        self.steps = 0
        self.sums = torch.zeros(len(self.names), self.agents, device=device)
        self.max_radius = None

    def observe(self, info):
        position = info["position_local"]
        if position.ndim != 3 or position.shape[1:] != (self.agents, 3):
            raise ValueError("agent metrics require [world, agent, 3] positions")
        forward = info["body_velocity_local_mps"][..., 0]
        speed_xy = torch.linalg.vector_norm(info["velocity_local"][..., :2], dim=-1)
        values = torch.stack((forward, (forward < -.005).float(), (forward < -.05).float(),
                              (speed_xy < .05).float(), info["home_coverage"],
                              info["command_body_velocity_mps"][..., 0], info["measured_yaw_rate_rps"].abs()))
        self.sums += values.mean(dim=1)
        radius = torch.linalg.vector_norm(position[..., :2], dim=-1)
        self.max_radius = radius.clone() if self.max_radius is None else torch.maximum(self.max_radius, radius)
        self.steps += 1

    def report(self):
        if not self.steps:
            raise ValueError("no per-agent observations")
        values = (self.sums / self.steps).T.detach().cpu().tolist()
        mean_max = self.max_radius.mean(0).detach().cpu().tolist()
        minimum_max = self.max_radius.amin(0).detach().cpu().tolist()
        return {"measurement_steps": self.steps,
                "definition": "Time mean over every policy step, then mean over worlds; max radius is historical within this evaluation, including independent resets.",
                "agents": [dict(agent=a, **dict(zip(self.names, row)),
                                mean_max_radius_m=mean_max[a], minimum_max_radius_m=minimum_max[a])
                           for a, row in enumerate(values)]}
