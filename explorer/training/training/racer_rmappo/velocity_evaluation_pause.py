"""File handshake with the periodic coordinator, keeping live episodes intact."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tensor_digest(value):
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().contiguous().cpu().numpy()
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(str(key).encode())
                add(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                add(child)
        elif item is not None:
            digest.update(repr(item).encode())

    add(value)
    return digest.hexdigest()


def pause_fingerprint(backend, sampler_state):
    """Audit physical state, maps/ledgers, assignments, clocks, sensors and memory."""
    sections = {}
    perception = getattr(backend, 'dynamic_perception', None)
    if perception is not None:
        sections['dynamic_perception'] = tensor_digest((perception.snapshot(), perception.diagnostics))
    scene = getattr(backend, 'pedestrians', None)
    if scene is not None:
        sections['pedestrians'] = tensor_digest((scene.cfg, scene.base, scene.direction, scene.speed, scene.phase))
    for name in ("mapper", "scheduler", "history", "episodes", "completion", "coverage_milestones", "viewpoint_reference", "patch_cleanup", "probe"):
        component = getattr(backend, name, None)
        if component is not None:
            sections[name] = tensor_digest({k: v for k, v in vars(component).items()
                                             if isinstance(v, torch.Tensor)})
    teacher = getattr(backend, 'pose_teacher', None)
    if teacher is not None:
        sections['pose_teacher'] = tensor_digest({
            'calls': teacher.calls, 'label_calls': teacher.label_calls,
            'label_counts':getattr(teacher,'label_counts',None),
            'reference': {k: v for k, v in vars(teacher.reference).items() if isinstance(v, torch.Tensor)},
            'cleanup': (None if teacher.cleanup is None else
                        {k: v for k, v in vars(teacher.cleanup).items() if isinstance(v, torch.Tensor)})})
    controller = getattr(backend.probe, "controller", None)
    sensor = getattr(backend.probe, 'depth', None)
    if sensor is not None:
        sections['sensor_buffers'] = tensor_digest({k: v for k, v in vars(sensor).items()
                                                    if isinstance(v, torch.Tensor)})
    if isinstance(controller, torch.nn.Module):
        # PID registers transient integrals/filters as nonpersistent buffers:
        # state_dict() would omit exactly the episode state we need to protect.
        sections["controller_buffers"] = tensor_digest(dict(controller.named_buffers()))
        sections["controller_transients"] = tensor_digest({name: {
            k: v for k, v in vars(module).items() if isinstance(v, (torch.Tensor, tuple))}
            for name, module in controller.named_modules()})
    drone = getattr(backend.probe, "drone", None)
    if drone is not None:
        sections["motor_state"] = tensor_digest({k: v for k, v in vars(drone).items()
                                                 if isinstance(v, torch.Tensor)})
    sections["vehicle_state"] = tensor_digest(backend.probe.state(local=True))
    sections["backend"] = tensor_digest({
        k: getattr(backend, k, None) for k in ("previous_action", "home_completed", "team_completed", "control_steps",
                                             'sensor_age', '_lidar_map_changed', '_lidar_frame_fresh', '_lidar_now_s')})
    sections["sampler"] = tensor_digest(sampler_state)
    sections["timing"] = list(backend.probe.timing.snapshot())
    sections["torch_rng"] = tensor_digest(torch.get_rng_state())
    if torch.cuda.is_available():
        sections["cuda_rng"] = tensor_digest(torch.cuda.get_rng_state_all())
    return sections


class PeriodicEvaluationPause:
    def __init__(self, directory, backend, *, minimum_free_gib=7., poll_seconds=1.):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.minimum_free_gib = float(minimum_free_gib)
        self.poll_seconds = poll_seconds

    def __call__(self, checkpoint, update, sampler_state):
        before = pause_fingerprint(self.backend, sampler_state)
        free_gib = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            free_gib = torch.cuda.mem_get_info()[0] / 1024 ** 3
            if free_gib < self.minimum_free_gib:
                raise RuntimeError(f"saved u{update}; only {free_gib:.2f} GiB free for evaluation; "
                                   "keep checkpoint and reduce resident worlds before retrying")
        response = self.directory / f"response_{update:06d}.json"
        if response.exists():
            raise FileExistsError("refuse to reuse a previous evaluation handshake")
        request = self.directory / "request.json"
        atomic_json(request, dict(update=update, checkpoint=str(Path(checkpoint).resolve()),
                                  free_vram_gib=free_gib, fingerprint_before=before))
        started = time.monotonic()
        print(f"EVALUATION_PAUSE u{update}: simulator, maps, clocks and GRU retained", flush=True)
        while not response.exists():
            if time.monotonic() - started > 12 * 3600:
                raise TimeoutError("evaluation coordinator did not respond; checkpoint retained")
            time.sleep(self.poll_seconds)
        result = json.loads(response.read_text())
        after = pause_fingerprint(self.backend, sampler_state)
        unchanged = before == after
        atomic_json(self.directory / f"receipt_{update:06d}.json", dict(
            update=update, unchanged=unchanged, before=before, after=after,
            paused_wall_seconds=time.monotonic()-started, free_vram_gib=free_gib,
            evaluation_passed=bool(result.get("passed"))))
        if not unchanged:
            raise RuntimeError("training state changed while paused for evaluation")
        if not result.get("passed"):
            raise RuntimeError(f"periodic evaluation failed: {result.get('error')}")
        request.unlink()
        return not result.get("stop", False)
