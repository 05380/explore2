"""Source-scoped, replace-only static-map chunks; no transport or reward shaping.

Only sensor-local ObservedVoxelMap objects may publish. Surveyed priors are
installed out of band at each receiver, never transmitted as measurements.
Occupied > observed-uncertain > free is the conservative cross-source rule.
This first protocol assumes a common frame/clock and registered source IDs;
it does not solve authentication, moving objects, or map alignment.
"""
from dataclasses import dataclass
import itertools
import math
import numpy as np
from .exploration_mapping import MapSnapshot, UNKNOWN, FREE, OCCUPIED, ObservedVoxelMap

SCHEMA = 'source_map_chunk_v1'
FUSION = 'local_clipped_log_odds_v1'


def _triple(value, *, positive=False):
    if not isinstance(value, (tuple, list)) or len(value) != 3 or any(type(x) is not int or x < int(positive) for x in value):
        raise ValueError('expected three nonnegative integers (positive for tile shape)')
    return tuple(value)


def _bounds(spec, tile_shape, tile):
    tile = _triple(tile)
    lower = tuple(a*b for a,b in zip(tile, tile_shape))
    if any(a >= n for a,n in zip(lower,spec.shape)):
        raise ValueError('tile outside map')
    shape = tuple(min(b,n-a) for a,b,n in zip(lower,tile_shape,spec.shape))
    return tuple(slice(a,a+b) for a,b in zip(lower,shape)), shape


def _spec_dict(spec):
    return dict(origin=list(spec.origin), shape=list(spec.shape), resolution=spec.resolution, frame_id=spec.frame_id)


@dataclass(frozen=True)
class ChunkReceipt:
    accepted: bool
    reason: str
    revision: int
    newly_available_nonprior_voxels: int = 0
    exploration_reward: float = 0.0  # receipt is not a new physical observation


class LocalMapPublisher:
    def __init__(self, source_id, mapper, tile_shape=(4,4,4)):
        if not source_id or not isinstance(mapper, ObservedVoxelMap):
            raise ValueError('source-local ObservedVoxelMap required')
        self.source_id, self.mapper = source_id, mapper
        self.tile_shape = _triple(tile_shape, positive=True)

    def packets(self):
        """Full resync of measured tiles; each packet is a cumulative local tile.

        No acknowledgement assumptions: a lost packet is repaired by the next
        full resync. Tile versions use local fusion revision, not receive time.
        """
        m = self.mapper
        if set(m._watermarks) - {self.source_id}:
            raise ValueError('cannot publish fused peer evidence under local identity')
        if m.sensor_seen.any() and not m._watermarks:
            raise ValueError('sensor evidence lacks an owner watermark')
        packets = []
        ranges = [range((n+b-1)//b) for n,b in zip(m.spec.shape,self.tile_shape)]
        for tile in itertools.product(*ranges):
            sl,shape = _bounds(m.spec,self.tile_shape,tile)
            seen = m.sensor_seen[sl]
            if not seen.any():
                continue
            packets.append(dict(schema=SCHEMA, fusion=FUSION, spec=_spec_dict(m.spec),
                episode_id=m.episode_id, source_id=self.source_id, tile_shape=list(self.tile_shape),
                tile=list(tile), shape=list(shape), revision=m.revision, collected_time_s=m.time_s,
                sensor_seen=seen.astype(np.uint8).ravel().tolist(), log_odds=m.log_odds[sl].ravel().tolist()))
        return packets


class SourceMapInbox:
    def __init__(self, spec, episode_id, source_ids, trusted_launch, tile_shape=(4,4,4)):
        if not episode_id or not source_ids or len(set(source_ids)) != len(source_ids) or any(not isinstance(x,str) or not x for x in source_ids):
            raise ValueError('episode and unique registered sources required')
        self.spec, self.episode_id = spec, episode_id
        self.source_ids = frozenset(source_ids)
        self.tile_shape = _triple(tile_shape,positive=True)
        self.trusted_launch = np.asarray(trusted_launch)
        if self.trusted_launch.dtype != bool or self.trusted_launch.shape != spec.shape:
            raise ValueError('local surveyed prior must be a boolean map')
        self.trusted_launch = self.trusted_launch.copy()
        self.trusted_launch.setflags(write=False)
        self._tiles = {}
        self._ever_seen = np.zeros(spec.shape,dtype=bool)
        self.revision, self.time_s, self._receive_time = 0,0.,0.

    def receive(self, payload, *, sender_id, now_s):
        """Validate completely before mutating; caller supplies transport identity.

        Version ordering is per (source, tile), allowing different tiles to
        arrive out of order. Conflicting same-version payloads are errors.
        Invalid payloads do not revoke previously accepted static evidence.
        """
        required = {'schema','fusion','spec','episode_id','source_id','tile_shape','tile','shape','revision','collected_time_s','sensor_seen','log_odds'}
        if not isinstance(payload,dict) or set(payload) != required:
            raise ValueError('invalid chunk schema fields')
        p = payload
        if p['schema'] != SCHEMA or p['fusion'] != FUSION or p['spec'] != _spec_dict(self.spec):
            raise ValueError('map/fusion contract mismatch')
        if p['episode_id'] != self.episode_id or p['source_id'] not in self.source_ids or p['source_id'] != sender_id:
            raise ValueError('unregistered/wrong source or episode')
        if _triple(p['tile_shape'],positive=True) != self.tile_shape:
            raise ValueError('tile geometry mismatch')
        sl,shape = _bounds(self.spec,self.tile_shape,p['tile'])
        if _triple(p['shape'],positive=True) != shape:
            raise ValueError('invalid edge tile shape')
        v,t = p['revision'],p['collected_time_s']
        if type(v) is not int or v < 1 or type(t) not in (float,int) or not math.isfinite(t) or t < 0:
            raise ValueError('invalid source revision/time')
        if not math.isfinite(now_s) or now_s < self._receive_time or t > now_s + 1e-8:
            raise ValueError('nonmonotonic receive clock or future source time')
        seen,odds = np.asarray(p['sensor_seen']),np.asarray(p['log_odds'])
        if seen.shape != (math.prod(shape),) or odds.shape != seen.shape or seen.dtype.kind not in 'iu' or not np.isin(seen,[0,1]).all() or odds.dtype.kind not in 'fiu':
            raise ValueError('invalid evidence arrays')
        if not np.isfinite(odds).all() or np.any((odds < -2.) | (odds > 3.5)) or np.any(odds[seen==0] != 0) or not seen.any():
            raise ValueError('invalid cumulative sensor evidence')
        odds = odds.astype(np.float32).reshape(shape).copy()
        seen = seen.astype(bool).reshape(shape).copy()
        key = (sender_id,tuple(p['tile']))
        previous = self._tiles.get(key)
        if previous is not None:
            old_v,old_t,old_seen,old_odds = previous
            if v == old_v:
                if t != old_t or not np.array_equal(seen,old_seen) or not np.array_equal(odds,old_odds):
                    raise ValueError('conflicting same-version chunk')
                self._receive_time = now_s
                return ChunkReceipt(False,'duplicate',self.revision)
            if v < old_v:
                self._receive_time = now_s
                return ChunkReceipt(False,'stale',self.revision)
            if t <= old_t or np.any(old_seen & ~seen):
                raise ValueError('new version regresses timestamp or cumulative coverage')
        novel = int(np.count_nonzero(seen & ~self._ever_seen[sl] & ~self.trusted_launch[sl]))
        self._ever_seen[sl] |= seen
        self._tiles[key] = (v,t,seen,odds)
        self.revision += 1
        self.time_s = max(self.time_s,t)
        self._receive_time = now_s
        return ChunkReceipt(True,'replaced',self.revision,novel)

    def snapshot(self):
        free = self.trusted_launch.copy()
        uncertain = np.zeros(self.spec.shape,dtype=bool)
        occupied = np.zeros(self.spec.shape,dtype=bool)
        for (_,tile),(_,_,seen,odds) in self._tiles.items():
            sl,_ = _bounds(self.spec,self.tile_shape,tile)
            free[sl] |= seen & (odds <= -.2)
            uncertain[sl] |= seen & (odds > -.2) & (odds < .6)
            occupied[sl] |= seen & (odds >= .6)
        state = np.full(self.spec.shape,UNKNOWN,dtype=np.int8)
        state[free] = FREE
        state[uncertain] = UNKNOWN
        state[occupied] = OCCUPIED
        arrays = state,self._ever_seen.copy(),self.trusted_launch.copy()
        for a in arrays:a.setflags(write=False)
        return MapSnapshot(self.spec,self.episode_id,self.revision,self.time_s,*arrays)
