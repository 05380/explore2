"""Versioned depth-return semantics; no scene geometry enters this interface.

The default preserves archived finite-hit-only observations. The RTX contract
is opt-in for fresh, warmed-up Isaac frames, never for arbitrary hardware depth.
"""
import numpy as np

INVALID, HIT, MISS = 0, 1, 2
FINITE_HITS = "finite_hits_only_v1"
ISAAC_RTX = "isaac_rtx_positive_inf_miss_v1"


def render_near_m(camera):
    near = float(camera["min_depth_m"])
    render_near = float(camera.get("render_min_depth_m", near))
    contract = camera.get("depth_return_contract", FINITE_HITS)
    if contract not in (FINITE_HITS, ISAAC_RTX):
        raise ValueError("unsupported depth_return_contract")
    if not np.isfinite(render_near) or not 0 < render_near <= near:
        raise ValueError("render_min_depth_m must be positive and <= sensor minimum")
    if contract == ISAAC_RTX and render_near >= near:
        raise ValueError("RTX MISS requires a smaller render near clip to retain blind-zone occluders")
    return render_near


def classify_depth_returns(depth, camera):
    """Classify HIT / confirmed MISS / INVALID without changing raw evidence.

    Positive infinity means no surface only under the tested RTX contract.
    Finite surfaces beyond the usable range prove a clear segment up to that
    range. Zero, NaN, negative infinity and sub-minimum hits never clear space.
    Caller must reject stale/uninitialized frames before invoking fusion.
    """
    render_near_m(camera)
    near, far = float(camera["min_depth_m"]), float(camera["max_depth_m"])
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        raise ValueError("invalid sensor range")
    raw = np.asarray(depth)
    status = np.full(raw.shape, INVALID, dtype=np.uint8)
    finite = np.isfinite(raw)
    status[finite & (raw >= near) & (raw <= far)] = HIT
    if camera.get("depth_return_contract", FINITE_HITS) == ISAAC_RTX:
        status[np.isposinf(raw) | (finite & (raw > far))] = MISS
    return status


def depth_return_counts(depth, camera):
    status = classify_depth_returns(depth, camera)
    return {name: int(np.count_nonzero(status == code))
            for name, code in (("hit", HIT), ("miss", MISS), ("invalid", INVALID))}
