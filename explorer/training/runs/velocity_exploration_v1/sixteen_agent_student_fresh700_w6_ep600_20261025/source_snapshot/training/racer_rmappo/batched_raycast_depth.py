"""GPU-batched pinhole depth for static Isaac exploration scenes.

The training sensor casts every world/agent image against one combined Warp
mesh.  It follows the same body-frame camera axes, pixel-center intrinsics and
HIT/MISS contract as the RTX D455M path.  RTX cameras remain the evaluation
reference because this fast sensor intentionally excludes dynamic drone
geometry; peer avoidance is observed through explicit teammate tokens.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import torch


def pinhole_rays_body(camera: Mapping[str, object], *, device: str | torch.device) -> torch.Tensor:
    """Return normalized body-frame rays in row-major image order."""
    width, height = int(camera["width"]), int(camera["height"])
    fx, fy, cx, cy = (float(camera[key]) for key in ("fx", "fy", "cx", "cy"))
    if min(width, height) < 1 or min(fx, fy) <= 0.0 or not np.isfinite([fx, fy, cx, cy]).all():
        raise ValueError("invalid pinhole calibration")
    forward = torch.as_tensor(camera["forward_axis_body"], dtype=torch.float32, device=device)
    up = torch.as_tensor(camera["up_axis_body"], dtype=torch.float32, device=device)
    if forward.shape != (3,) or up.shape != (3,) or not torch.isfinite(forward).all() or not torch.isfinite(up).all():
        raise ValueError("invalid body-frame camera axes")
    forward = forward / torch.linalg.vector_norm(forward)
    up = up / torch.linalg.vector_norm(up)
    if abs(float(torch.dot(forward, up))) > 1.0e-5:
        raise ValueError("camera forward/up axes must be orthogonal")
    right = torch.linalg.cross(forward, up)
    rows = torch.arange(height, dtype=torch.float32, device=device)
    cols = torch.arange(width, dtype=torch.float32, device=device)
    v, u = torch.meshgrid(rows, cols, indexing="ij")
    rays = (
        forward[None, :]
        + ((u.reshape(-1) - cx) / fx)[:, None] * right[None, :]
        - ((v.reshape(-1) - cy) / fy)[:, None] * up[None, :]
    )
    return rays / torch.linalg.vector_norm(rays, dim=-1, keepdim=True)


def _box_mesh(center: np.ndarray, size: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    signs = np.asarray(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    vertices = signs * (size[None, :] * 0.5)
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vertices = vertices @ rotation.T + center[None, :]
    faces = np.asarray(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _cylinder_mesh(center: np.ndarray, size: np.ndarray, yaw: float, segments: int) -> tuple[np.ndarray, np.ndarray]:
    if segments < 8:
        raise ValueError("cylinder mesh needs at least eight segments")
    # The USD cylinder is scaled from radius 0.5 and height 1.0.  Scene trees
    # therefore use size=(diameter_x, diameter_y, height).
    angles = np.arange(segments, dtype=np.float32) * (2.0 * np.pi / segments) + float(yaw)
    xy = np.stack((0.5 * size[0] * np.cos(angles), 0.5 * size[1] * np.sin(angles)), axis=-1)
    bottom = np.c_[xy, np.full(segments, -0.5 * size[2], dtype=np.float32)]
    top = np.c_[xy, np.full(segments, 0.5 * size[2], dtype=np.float32)]
    vertices = np.vstack((bottom, top, [[0.0, 0.0, -0.5 * size[2]], [0.0, 0.0, 0.5 * size[2]]])).astype(np.float32)
    vertices += center[None, :]
    bottom_center, top_center = 2 * segments, 2 * segments + 1
    faces: list[list[int]] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.extend(
            ([index, nxt, segments + nxt], [index, segments + nxt, segments + index],
             [bottom_center, nxt, index], [top_center, segments + index, segments + nxt])
        )
    return vertices, np.asarray(faces, dtype=np.int32)


def combined_static_scene_mesh(
    scene_size_xy: Sequence[float],
    world_obstacles: Sequence[Sequence[Mapping[str, object]]],
    world_origins: Sequence[Sequence[float]],
    *,
    cylinder_segments: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact box/cylinder training geometry for every world."""
    origins = np.asarray(world_origins, dtype=np.float32)
    scene_size = np.asarray(scene_size_xy, dtype=np.float32)
    if origins.shape != (len(world_obstacles), 3) or scene_size.shape != (2,) or np.any(scene_size <= 0.0):
        raise ValueError("invalid world geometry dimensions")
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0
    for origin, obstacles in zip(origins, world_obstacles):
        items = [
            {"shape": "box", "position_m": [0.0, 0.0, -0.05], "size_m": [*scene_size, 0.1]}
        ] + list(obstacles)
        for item in items:
            center = np.asarray(item["position_m"], dtype=np.float32) + origin
            size = np.asarray(item["size_m"], dtype=np.float32)
            if center.shape != (3,) or size.shape != (3,) or np.any(size <= 0.0) or not np.isfinite(center).all():
                raise ValueError("invalid obstacle transform")
            shape = str(item.get("shape", "box"))
            if shape == "box":
                item_vertices, item_faces = _box_mesh(center, size, float(item.get("yaw_rad", 0.0)))
            elif shape == "cylinder":
                item_vertices, item_faces = _cylinder_mesh(
                    center, size, float(item.get("yaw_rad", 0.0)), cylinder_segments
                )
            else:
                raise ValueError(f"unsupported raycast obstacle shape: {shape}")
            vertices.append(item_vertices)
            faces.append(item_faces + vertex_offset)
            vertex_offset += len(item_vertices)
    return np.concatenate(vertices, axis=0), np.concatenate(faces, axis=0)


def _quat_apply_many(quaternions: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Rotate common [R,3] vectors by each [S,4] wxyz quaternion."""
    if quaternions.ndim != 2 or quaternions.shape[-1] != 4 or vectors.ndim != 2 or vectors.shape[-1] != 3:
        raise ValueError("invalid quaternion/vector batch")
    xyz = quaternions[:, None, 1:]
    vector_batch = vectors[None, :, :].expand(len(quaternions), -1, -1)
    t = 2.0 * torch.linalg.cross(xyz.expand_as(vector_batch), vector_batch, dim=-1)
    return vector_batch + quaternions[:, None, :1] * t + torch.linalg.cross(
        xyz.expand_as(t), t, dim=-1
    )


class BatchedRaycastDepth:
    """One GPU mesh and one batched ray launch for W x A cameras."""

    backend = "warp_static_mesh"

    def __init__(
        self,
        camera: Mapping[str, object],
        scene_size_xy: Sequence[float],
        world_obstacles: Sequence[Sequence[Mapping[str, object]]],
        world_origins: Sequence[Sequence[float]],
        *,
        agents_per_world: int,
        device: str | torch.device,
    ) -> None:
        from .warp_raycast_runtime import make_mesh

        self.device = torch.device(device)
        self.num_worlds = len(world_obstacles)
        self.num_agents = int(agents_per_world)
        self.camera = dict(camera)
        self.width, self.height = int(camera["width"]), int(camera["height"])
        self.near, self.far = float(camera["min_depth_m"]), float(camera["max_depth_m"])
        self.rays_body = pinhole_rays_body(camera, device=self.device)
        forward = torch.as_tensor(camera["forward_axis_body"], dtype=torch.float32, device=self.device)
        forward = forward / torch.linalg.vector_norm(forward)
        self.axial_scale = self.rays_body @ forward
        if torch.any(self.axial_scale <= 0.0):
            raise ValueError("pinhole contains rays behind the camera")
        self.mount_body = torch.as_tensor(camera["mount_position_body_m"], dtype=torch.float32, device=self.device)
        vertices, faces = combined_static_scene_mesh(scene_size_xy, world_obstacles, world_origins)
        self.mesh_vertex_count, self.mesh_triangle_count = len(vertices), len(faces)
        self.mesh = make_mesh(vertices, faces, device=str(self.device))
        self.max_radial_distance = self.far / float(self.axial_scale.min())

    def capture(self, states_wxyz: torch.Tensor) -> dict[str, torch.Tensor | object]:
        from .warp_raycast_runtime import first_hit_distances

        state = torch.as_tensor(states_wxyz, dtype=torch.float32, device=self.device)
        expected = (self.num_worlds, self.num_agents, 13)
        if tuple(state.shape) != expected or not torch.isfinite(state).all():
            raise ValueError(f"states must be finite with shape {expected}")
        flat = state.reshape(-1, 13)
        quaternions = flat[:, 3:7]
        quaternions = quaternions / torch.linalg.vector_norm(quaternions, dim=-1, keepdim=True)
        directions_w = _quat_apply_many(quaternions, self.rays_body)
        mount_w = _quat_apply_many(quaternions, self.mount_body[None, :])[:, 0]
        camera_positions = flat[:, :3] + mount_w
        ray_starts = camera_positions[:, None, :].expand_as(directions_w)
        radial = first_hit_distances(
            ray_starts,
            directions_w,
            self.mesh,
            self.max_radial_distance,
        )
        radial = radial.reshape(self.num_worlds, self.num_agents, self.height, self.width)
        axial = radial * self.axial_scale.reshape(1, 1, self.height, self.width)
        # Obstacles hit beyond the configured axial far plane are bounded MISS
        # observations, matching the verified RTX +Inf contract.
        beyond = axial > self.far
        radial = radial.masked_fill(beyond, float("inf"))
        axial = axial.masked_fill(beyond, float("inf"))
        return {
            "backend": self.backend,
            "distance_to_image_plane": axial,
            "distance_to_camera": radial,
            "camera_positions_w": camera_positions.reshape(self.num_worlds, self.num_agents, 3),
        }

    def close(self) -> None:
        self.mesh = None

