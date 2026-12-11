"""Bound an arrived viewpoint's observation attempt without inventing information."""
import math


class ObservationAttempt:
    """Only accepted fresh frames while settled can end an attempt.

    OBSERVED retains the existing valid map-update criterion. Uninformative
    attempts release the target after a dwell, but are NOT completed goals,
    exploration completion, new information or a reason to relax clearance.
    """
    def __init__(self, max_uninformative_s=1.0, min_frames=3):
        if not math.isfinite(max_uninformative_s) or max_uninformative_s <= 0:
            raise ValueError('observation dwell must be finite and positive')
        if min_frames < 2 or int(min_frames) != min_frames:
            raise ValueError('observation dwell requires at least two fresh frames')
        self.max_uninformative_s = max_uninformative_s
        self.min_frames = min_frames
        self.reset()

    def reset(self):
        self.since = None
        self.last_time = None
        self.frames = 0

    def update(self, reached, fusion, now):
        if not math.isfinite(now):
            raise ValueError('invalid observation time')
        if not reached:
            self.reset()
            return None
        if not fusion.accepted or (self.last_time is not None and now <= self.last_time):
            return None
        self.last_time = now
        if fusion.valid_rays > 0 and fusion.free_updates + fusion.occupied_updates > 0:
            self.reset()
            return 'OBSERVED'
        if self.since is None:
            self.since = now
        self.frames += 1
        if self.frames >= self.min_frames and now - self.since >= self.max_uninformative_s - 1e-9:
            reason = 'NO_VALID_DEPTH' if fusion.valid_rays == 0 else 'NO_MAP_UPDATE'
            self.reset()
            return reason
        return None
