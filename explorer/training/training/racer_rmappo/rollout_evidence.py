"""Archive nonterminal successors before reset/update, including time limits.

This is the bounded vector diagnostic's evidence format. True terminals with
no successor must be handled by a future production collector, not padded here.
"""
import hashlib
import math
import numpy as np

SUCCESSOR_EVIDENCE_VERSION = 'pre_reset_successor_v1'


def successor_fields(observation, successor, elapsed_s, *, allow_zero_duration=False):
    if successor is None:
        raise ValueError('nonterminal transition requires its pre-reset successor')
    if successor.batch.episode_id != observation.batch.episode_id:
        raise ValueError('successor belongs to another episode or world')
    if (not math.isfinite(elapsed_s) or elapsed_s < 0 or (elapsed_s == 0 and not allow_zero_duration) or
            not math.isclose(successor.time_s-observation.time_s, elapsed_s, abs_tol=1e-7, rel_tol=0)):
        raise ValueError('successor time does not match actual transition duration')
    if successor.batch.map_revision < observation.batch.map_revision:
        raise ValueError('successor map revision regressed')
    if set(successor.tensors) != set(observation.tensors):
        raise ValueError('successor observation schema changed')
    return dict(successor_observation=successor,
        observation_time_s=observation.time_s, map_revision=observation.batch.map_revision,
        next_observation_time_s=successor.time_s, next_map_revision=successor.batch.map_revision,
        next_episode_id=successor.batch.episode_id, next_batch_id=successor.batch.batch_id)


def pack_rollout(rows):
    if not rows:
        raise ValueError('cannot archive empty rollout')
    keys=tuple(rows[0]['observation'].tensors)
    for row in rows:
        if row['terminated']:
            raise ValueError('bounded successor archive does not accept true terminal padding')
        for name in ('observation', 'successor_observation'):
            if set(row[name].tensors) != set(keys):
                raise ValueError('mixed observation schemas')
    arrays={k:np.stack([r['observation'].tensors[k] for r in rows]) for k in keys}
    arrays.update({'next_'+k:np.stack([r['successor_observation'].tensors[k] for r in rows]) for k in keys})
    arrays.update({k:np.asarray([r[k] for r in rows]) for k in rows[0]
        if k not in ('observation','successor_observation')})
    if any(a.dtype == object for a in arrays.values()):
        raise ValueError('rollout archive must not require pickle')
    return arrays


def tensor_digests(tensors):
    """Fingerprint the array representation saved at collection time."""
    return {k:hashlib.sha256(str(v.dtype).encode()+str(v.shape).encode()+v.tobytes()).hexdigest()
        for k,v in tensors.items()}


def successor_record(observation, successor):
    return dict(source_batch_id=observation.batch.batch_id,episode_id=successor.batch.episode_id,
        time_s=successor.time_s,batch=dict(batch_id=successor.batch.batch_id,
            episode_id=successor.batch.episode_id,map_revision=successor.batch.map_revision),
        tensor_sha256=tensor_digests(successor.tensors))


def transition_successor_fields(observation, successor, elapsed_s, terminated, truncated=False):
    """Represent a true terminal explicitly; zeros in its archive are not observations."""
    if not terminated:
        return dict(next_observation_valid=True,**successor_fields(observation,successor,elapsed_s,allow_zero_duration=truncated))
    if successor is not None:raise ValueError('true terminal must not use a bootstrap observation')
    if not math.isfinite(elapsed_s) or elapsed_s<0:raise ValueError('terminal transition needs nonnegative physical duration')
    return dict(successor_observation=None,next_observation_valid=False,
        observation_time_s=observation.time_s,map_revision=observation.batch.map_revision,
        next_observation_time_s=observation.time_s+elapsed_s,next_map_revision=-1,
        next_episode_id='',next_batch_id='')


def pack_episode_rollout(rows):
    """Same archive as diagnostic v2, plus an explicit invalid flag for terminals."""
    if not rows:raise ValueError('cannot archive empty rollout')
    keys=tuple(rows[0]['observation'].tensors)
    for row in rows:
        if bool(row['next_observation_valid'])==bool(row['terminated']):raise ValueError('bootstrap-valid flag contradicts terminal')
        if row['terminated']:
            if row['successor_observation'] is not None or row['next_value']!=0.:
                raise ValueError('true terminals cannot bootstrap')
        elif row['successor_observation'] is None:raise ValueError('missing ordinary or timeout successor')
    arrays={k:np.stack([r['observation'].tensors[k] for r in rows]) for k in keys}
    arrays.update({'next_'+k:np.stack([np.zeros_like(r['observation'].tensors[k]) if r['terminated']
        else r['successor_observation'].tensors[k] for r in rows]) for k in keys})
    arrays.update({k:np.asarray([r[k] for r in rows]) for k in rows[0] if k not in ('observation','successor_observation')})
    if any(a.dtype==object for a in arrays.values()):raise ValueError('rollout archive must not require pickle')
    return arrays
