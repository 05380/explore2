"""Sensor-only polar U-depth candidates, 3D components and CV Kalman tracks.

This is a geometry detector, not a semantic person classifier. A stationary
person remains an avoidance obstacle. NumPy is a correctness-first reference
implementation; benchmark host transfers before large GPU training runs.
"""
import itertools
import numpy as np
import torch


def components(cells, offsets, wrap=None):
    groups = {}
    for i, cell in enumerate(cells):
        groups.setdefault(tuple(cell), []).append(i)
    result = []
    while groups:
        seed = next(iter(groups))
        stack, members = [seed], groups.pop(seed)
        while stack:
            cell = stack.pop()
            for delta in offsets:
                adjacent = tuple(a+b for a, b in zip(cell, delta))
                if wrap is not None:
                    adjacent = (adjacent[0] % wrap, *adjacent[1:])
                if adjacent in groups:
                    members.extend(groups.pop(adjacent))
                    stack.append(adjacent)
        result.append(np.asarray(members, dtype=np.int64))
    return result


def detect_cylinders(points, origin, cfg):
    """Gravity-aligned local-world XYZ, full scan (not the Actor range image).

    Occupied azimuth/range bins form polar U-depth proposals. Connected 3D
    voxels validate each proposal. Returns cylinders and original point IDs.
    """
    valid = np.isfinite(points).all(1)
    valid &= (points[:, 2] > cfg['ground_z_m']+.15) & (points[:, 2] < cfg['ground_z_m']+2.3)
    ids = np.flatnonzero(valid)
    p = points[ids]
    if not len(p):
        return []
    delta = p[:, :2]-origin[:2]
    bins = int(cfg['azimuth_bins'])
    theta = np.floor((np.arctan2(delta[:, 1], delta[:, 0])+np.pi)/(2*np.pi)*bins).astype(int) % bins
    radial = np.floor(np.linalg.norm(delta, axis=1)/cfg['range_bin_m']).astype(int)
    # Bridge a one-bin sampling hole in non-repeating MID360 azimuth samples;
    # the subsequent 3D connectivity test still separates distant surfaces.
    neighbors2 = [(a, r) for a in range(-2, 3) for r in (-1, 0, 1) if a or r]
    neighbors3 = [x for x in itertools.product((-1, 0, 1), repeat=3) if any(x)]
    proposals = components(np.stack((theta, radial), -1), neighbors2, bins)
    detections = []
    for proposal in proposals:
        if len(proposal) < cfg['minimum_points']:
            continue
        voxels = np.floor(p[proposal]/cfg['cluster_voxel_m']).astype(int)
        for group in components(voxels, neighbors3):
            indices = proposal[group]
            if len(indices) < cfg['minimum_points']:
                continue
            cloud = p[indices]
            span = np.ptp(cloud, axis=0)
            if span[2] < cfg['minimum_visible_height_m'] or max(span[:2]) > cfg['maximum_diameter_m']:
                continue
            # Partial surfaces bias the centroid toward the sensor. Use a small
            # prior offset, and keep radius/covariance conservative.
            xy = (cloud[:, :2].min(0)+cloud[:, :2].max(0))/2
            direction = xy-origin[:2]
            xy += cfg['surface_center_offset_m']*direction/max(np.linalg.norm(direction), 1e-6)
            radius = max(cfg['minimum_radius_m'], np.linalg.norm(cloud[:, :2]-xy, axis=1).max())
            if radius > cfg['maximum_diameter_m']/2:
                continue
            height = max(cfg['minimum_height_m'], cloud[:, 2].max()-cfg['ground_z_m'])
            center = np.array([*xy, cfg['ground_z_m']+height/2])
            detections.append((center, radius, height, ids[indices]))
    return detections


class Track:
    def __init__(self, detection, now, identity):
        center, self.radius, self.height, _ = detection
        self.x = np.r_[center, np.zeros(3)]
        self.P = np.diag([.09]*3+[4.]*3)
        self.time = self.last_seen = float(now)
        self.hits, self.identity = 1, identity

    def predicted(self, now, cfg):
        dt = max(0., float(now)-self.time)
        F = np.eye(6); F[:3, 3:] = np.eye(3)*dt
        G = np.concatenate((np.eye(3)*dt*dt/2, np.eye(3)*dt), axis=0)
        return F@self.x, F@self.P@F.T + G@G.T*cfg['acceleration_std_mps2']**2

    def update(self, detection, now, cfg):
        x, P = self.predicted(now, cfg)
        R = np.eye(3)*cfg['measurement_std_m']**2
        K = np.linalg.solve(P[:3, :3]+R, P[:3, :]).T
        self.x = x+K@(detection[0]-x[:3])
        I_KH = np.eye(6); I_KH[:, :3] -= K
        self.P = I_KH@P@I_KH.T+K@R@K.T  # Joseph form
        self.radius = max(detection[1], .95*self.radius)
        self.height = max(detection[2], .95*self.height)
        self.time = self.last_seen = float(now)
        self.hits += 1


class PedestrianPerception:
    feature_dim = 14

    def __init__(self, cfg, worlds, agents, *, device):
        self.cfg, self.worlds, self.agents, self.device = dict(cfg), worlds, agents, device
        self.tracks = [[[] for _ in range(agents)] for _ in range(worlds)]
        self.pending = [{} for _ in range(worlds)]
        self.next_id = [0]*worlds
        self.diagnostics = torch.zeros(worlds, agents, 3, device=device)

    def reset_indices(self, ids):
        for w in ids:
            w = int(w)
            self.tracks[w] = [[] for _ in range(self.agents)]
            self.pending[w].clear(); self.next_id[w] = 0
            self.diagnostics[w] = 0

    def associate(self, w, a, detections, now):
        cfg = self.cfg
        tracks = [t for t in self.tracks[w][a] if now-t.last_seen <= cfg['track_timeout_s']]
        pairs = []
        for i, track in enumerate(tracks):
            x, P = track.predicted(now, cfg)
            S = P[:3, :3]+np.eye(3)*cfg['measurement_std_m']**2
            for j, detection in enumerate(detections):
                d = detection[0]-x[:3]
                distance = float(d@np.linalg.solve(S, d))
                if distance < cfg['association_mahalanobis_sq'] and np.linalg.norm(d) < cfg['association_distance_m']:
                    pairs.append((distance, i, j))
        used_tracks, used_detections = set(), set()
        # Deterministic gated global-nearest association; no identity oracle.
        for _, i, j in sorted(pairs):
            if i not in used_tracks and j not in used_detections:
                tracks[i].update(detections[j], now, cfg)
                used_tracks.add(i); used_detections.add(j)
        for j, detection in enumerate(detections):
            if j not in used_detections:
                tracks.append(Track(detection, now, self.next_id[w]))
                self.next_id[w] += 1
        # Bounded work/storage; all detections are still excluded from mapping.
        tracks.sort(key=lambda t: (-t.last_seen, -t.hits, t.identity))
        self.tracks[w][a] = tracks[:cfg['maximum_tracks']]

    def process(self, raw, resolution):
        """Only fresh acquired point clouds enter detection; returns endpoint mask.

        Static endpoints need repeated observations. Suspect returns are kept in
        range history/track tokens but are not committed as occupied map cells.
        """
        endpoint_ok = torch.zeros_like(raw['ranges'], dtype=torch.bool)
        cfg = self.cfg
        for w in torch.nonzero(raw['fresh']).flatten().tolist():
            now = float(raw['frame_end_s'][w])
            points = raw['point_cloud_local'][w].detach().cpu().numpy()
            origins = raw['frame_pose_local'][w, :, :3].detach().cpu().numpy()
            suspect_cells = set()
            for a in range(self.agents):
                detections = detect_cylinders(points[a], origins[a], cfg)
                self.associate(w, a, detections, now)
                for d in detections:
                    suspect_cells.update(map(tuple, np.floor(points[a, d[3]]/resolution).astype(int)))
                self.diagnostics[w, a, 0] = len(detections)
                self.diagnostics[w, a, 1] = len(self.tracks[w][a])
            ends = (raw['ray_starts_local'][w]+raw['ray_directions'][w]*raw['ranges'][w, ..., None]).detach().cpu().numpy()
            finite = np.isfinite(ends).all(-1)
            cells = np.floor(np.where(finite[..., None], ends, 0.)/resolution).astype(int)
            suspect = np.zeros_like(finite)
            # Central fusion excludes every agent's suspects; Actor tracks stay
            # local. Evaluate at ray time so moving returns are not map ghosts.
            offsets = raw['point_time_offsets_s'].detach().cpu().numpy()
            for row in self.tracks[w]:
                for t in row:
                    if now-t.last_seen > cfg['track_timeout_s']:
                        continue
                    x, P = t.predicted(now, cfg)
                    center = x[:3]+offsets[:, None]*x[3:]
                    margin = cfg['map_exclusion_margin_m']+min(.5, np.sqrt(np.trace(P[:2, :2])))
                    suspect |= (np.linalg.norm(ends[..., :2]-center[None, :, :2], axis=-1) <= t.radius+margin) & (np.abs(ends[..., 2]-center[None, :, 2]) <= t.height/2+margin)
            for a, r in zip(*np.nonzero(finite)):
                if tuple(cells[a, r]) in suspect_cells:
                    suspect[a, r] = True
            suspect_cells.update(map(tuple, cells[finite & suspect]))
            pending = self.pending[w]
            # Expire intermittently seen evidence. Each cell gets at most one
            # vote per scan, regardless of ray count or observing aircraft.
            for key in list(pending):
                if now-pending[key][1] > cfg['static_evidence_timeout_s'] or key in suspect_cells:
                    del pending[key]
            safe_cells = set(map(tuple, cells[finite & ~suspect]))-suspect_cells
            for key in safe_cells:
                first, last, count = pending.get(key, (now, -1., 0))
                pending[key] = (first, now, count+int(now > last+1e-6))
            keep = np.zeros_like(finite)
            for a, r in zip(*np.nonzero(finite & ~suspect)):
                entry = pending.get(tuple(cells[a, r]))
                keep[a, r] = entry is not None and entry[2] >= cfg['static_confirmation_scans'] and now-entry[0]+1e-6 >= cfg['static_confirmation_s']
            self.diagnostics[w, :, 2] = torch.as_tensor((finite & ~keep).sum(-1)/np.maximum(finite.sum(-1), 1), device=self.device)
            endpoint_ok[w] = torch.as_tensor(keep, device=self.device)
        return endpoint_ok

    def observation(self, state, now):
        """14D body-yaw-relative estimated features; no simulator scene input.

        xyz/40, relative velocity/4, radius/2, height/3, position sigma/2,
        velocity sigma/4, age/TTL, confidence, confirmed, estimated speed/4.
        Unconfirmed tracks are valid obstacles from their very first return.
        """
        data = np.zeros((self.worlds, self.agents, self.cfg['actor_slots'], self.feature_dim), np.float32)
        mask = np.zeros(data.shape[:-1], bool)
        s = state.detach().cpu().numpy(); times = now.detach().cpu().numpy()
        for w in range(self.worlds):
            for a in range(self.agents):
                qw, qx, qy, qz = s[w, a, 3:7]
                yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
                c, sn = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]])
                candidates = []
                for t in self.tracks[w][a]:
                    age = float(times[w])-t.last_seen
                    if age > self.cfg['track_timeout_s']:
                        continue
                    x, P = t.predicted(times[w], self.cfg)
                    p = rotation@(x[:3]-s[w, a, :3]); v = rotation@(x[3:]-s[w, a, 7:10])
                    tca = np.clip(-p@v/max(v@v, 1e-6), 0, 3)
                    priority = np.linalg.norm(p+v*tca)-t.radius
                    feature = np.r_[p/40, v/4, t.radius/2, t.height/3, np.sqrt(np.trace(P[:3, :3]))/2,
                        np.sqrt(np.trace(P[3:, 3:]))/4, age/self.cfg['track_timeout_s'],
                        min(1., t.hits/self.cfg['confirmation_hits']), float(t.hits >= self.cfg['confirmation_hits']), np.linalg.norm(x[3:])/4]
                    candidates.append((priority, t.identity, feature))
                for k, (_, _, feature) in enumerate(sorted(candidates, key=lambda v: (v[0], v[1]))[:self.cfg['actor_slots']]):
                    data[w, a, k] = np.clip(feature, -5, 5); mask[w, a, k] = True
        return dict(dynamic_obstacles=torch.as_tensor(data, device=self.device), dynamic_obstacle_valid=torch.as_tensor(mask, device=self.device))

    def snapshot(self):
        return dict(next_id=self.next_id, pending=[sorted(x.items()) for x in self.pending],
                    tracks=[[[dict(x=t.x.tolist(), P=t.P.tolist(), time=t.time, last_seen=t.last_seen,
                        radius=float(t.radius), height=float(t.height), hits=t.hits, identity=t.identity)
                        for t in row] for row in world] for world in self.tracks])
