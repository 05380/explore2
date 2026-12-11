"""Minimal Torch/Warp bridge used by the batched static-scene camera.

This module is imported only after Isaac's SimulationApp has initialized Warp.
Keeping it separate lets geometry and camera-contract tests run in ordinary
Python without an Isaac installation on the import path.
"""

import numpy as np
import torch
import warp as wp


@wp.kernel
def _first_hit_distance(
    mesh_id: wp.uint64,
    starts: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
    distances: wp.array(dtype=wp.float32),
    max_distance: float,
):
    index = wp.tid()
    distance = float(0.0)
    barycentric_u = float(0.0)
    barycentric_v = float(0.0)
    sign = float(0.0)
    normal = wp.vec3()
    face = int(0)
    hit = wp.mesh_query_ray(
        mesh_id,
        starts[index],
        directions[index],
        max_distance,
        distance,
        barycentric_u,
        barycentric_v,
        sign,
        normal,
        face,
    )
    if hit:
        distances[index] = distance


def make_mesh(vertices: np.ndarray, faces: np.ndarray, device: str) -> wp.Mesh:
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    return wp.Mesh(
        points=wp.array(vertices, dtype=wp.vec3, device=device),
        indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=device),
    )


def first_hit_distances(
    starts: torch.Tensor, directions: torch.Tensor, mesh: wp.Mesh, max_distance: float
) -> torch.Tensor:
    if starts.shape != directions.shape or starts.shape[-1] != 3:
        raise ValueError("ray starts/directions must have identical [...,3] shape")
    original_shape = starts.shape[:-1]
    torch_device = wp.device_to_torch(mesh.device)
    starts_flat = starts.to(torch_device).reshape(-1, 3).contiguous()
    directions_flat = directions.to(torch_device).reshape(-1, 3).contiguous()
    distances = torch.full(
        (len(starts_flat),), float("inf"), dtype=torch.float32, device=torch_device
    ).contiguous()
    wp.launch(
        kernel=_first_hit_distance,
        dim=len(starts_flat),
        inputs=[
            mesh.id,
            wp.from_torch(starts_flat, dtype=wp.vec3),
            wp.from_torch(directions_flat, dtype=wp.vec3),
            wp.from_torch(distances, dtype=wp.float32),
            float(max_distance),
        ],
        device=mesh.device,
    )
    wp.synchronize()
    return distances.to(starts.device).reshape(original_shape)

