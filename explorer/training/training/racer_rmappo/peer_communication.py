"""Received trajectory commitments on one episode's shared simulation clock.

No ROS or scene truth. This inbox is an interface for future native swarm
execution, not a transport, simultaneous-plan negotiation or flight controller.
Known peers remain required after packet loss; unavailable intent raises.
"""
from dataclasses import dataclass
import math
from .native_trajectory import BSplineTrajectory,PeerIntent


@dataclass(frozen=True)
class PeerTrajectoryUpdate:
    trajectory:BSplineTrajectory
    sequence:int
    sent_time_s:float
    valid_until_s:float
    radius_m:float

    def __post_init__(self):
        t=self.trajectory
        if type(self.sequence) is not int or self.sequence<0:raise ValueError('invalid peer sequence')
        if not all(math.isfinite(x) for x in (self.sent_time_s,self.valid_until_s,self.radius_m)):
            raise ValueError('nonfinite peer message')
        if self.sent_time_s<0 or self.valid_until_s<self.sent_time_s or self.radius_m<=0:
            raise ValueError('invalid peer validity or envelope')
        if t.start_time>self.sent_time_s+1e-6:raise ValueError('only already-active commitments may be published')
        if any(not isinstance(x,str) or not x for x in (t.drone_id,t.trajectory_id,t.episode_id,t.frame_id)):
            raise ValueError('missing peer identity')
        if type(t.map_revision) is not int or t.map_revision<0:raise ValueError('invalid peer map revision')
        # A validity extension is meaningful only if the endpoint can hold.
        t.sample(self.valid_until_s)

    def to_payload(self):
        return dict(schema='peer_trajectory_update_v1',sequence=self.sequence,
            sent_time_s=self.sent_time_s,valid_until_s=self.valid_until_s,
            radius_m=self.radius_m,trajectory=self.trajectory.to_dict())

    @classmethod
    def from_payload(cls,payload):
        if payload.get('schema')!='peer_trajectory_update_v1':raise ValueError('unknown peer message schema')
        d=payload['trajectory']
        if d.get('schema')!='native_bspline_v1' or d.get('degree')!=5:raise ValueError('unknown peer trajectory schema')
        t=BSplineTrajectory(d['knots'],d['position_controls'],d['yaw_controls'],d['start_time_s'],
            drone_id=d['drone_id'],trajectory_id=d['trajectory_id'],episode_id=d['episode_id'],
            map_revision=d['map_revision'],frame_id=d['frame_id'])
        if not math.isfinite(d['duration_s']) or abs(t.duration-d['duration_s'])>1e-8:
            raise ValueError('inconsistent peer trajectory duration')
        return cls(t,payload['sequence'],payload['sent_time_s'],payload['valid_until_s'],payload['radius_m'])


class PeerIntentUnavailable(RuntimeError):
    def __init__(self,reasons):
        self.reasons=dict(reasons)
        super().__init__('required peer commitments unavailable: '+str(self.reasons))


class PeerIntentInbox:
    def __init__(self,*,episode_id,frame_id,local_id,peer_radii_m,max_source_age_s=1.):
        if any(not isinstance(x,str) or not x for x in (episode_id,frame_id,local_id)):
            raise ValueError('nonempty inbox identities required')
        if not math.isfinite(max_source_age_s) or max_source_age_s<=0:raise ValueError('invalid source age limit')
        if local_id in peer_radii_m:raise ValueError('local drone is not its own peer')
        if any(not isinstance(k,str) or not k or not math.isfinite(v) or v<=0 for k,v in peer_radii_m.items()):
            raise ValueError('invalid peer registry')
        self.episode_id,self.frame_id,self.local_id=episode_id,frame_id,local_id
        self.peer_radii_m=dict(peer_radii_m);self.max_source_age_s=float(max_source_age_s)
        self._records={};self._last_valid_sent={};self._latest_time_s=0.

    def _time(self,now_s):
        if not math.isfinite(now_s) or now_s<0 or now_s<self._latest_time_s-1e-6:
            raise ValueError('shared simulation clock moved backwards or is invalid')
        self._latest_time_s=max(self._latest_time_s,now_s)

    def reset(self,episode_id):
        if not isinstance(episode_id,str) or not episode_id or episode_id==self.episode_id:
            raise ValueError('reset requires a new episode identity')
        self.episode_id=episode_id;self._records.clear();self._last_valid_sent.clear();self._latest_time_s=0.

    def receive(self,update,*,now_s):
        self._time(now_s)
        # Copy received data; subsequent sender mutation cannot change a commitment.
        update=PeerTrajectoryUpdate.from_payload(update.to_payload());t=update.trajectory;peer=t.drone_id
        if peer not in self.peer_radii_m:return dict(accepted=False,reason='UNREGISTERED_PEER')
        if t.episode_id!=self.episode_id or t.frame_id!=self.frame_id:
            return dict(accepted=False,reason='PEER_FRAME_OR_EPISODE_MISMATCH')
        previous=self._records.get(peer)
        if previous is not None:
            if update.sequence<previous['update'].sequence:return dict(accepted=False,reason='OUT_OF_ORDER')
            if update.sequence==previous['update'].sequence:
                if update.to_payload()!=previous['update'].to_payload():
                    previous['invalid_reason']='CONFLICTING_SAME_SEQUENCE'
                    return dict(accepted=False,reason='CONFLICTING_SAME_SEQUENCE')
                # Repeated delivery is not a fresh commitment or a TTL extension.
                return dict(accepted=False,reason='DUPLICATE')
        reason=None
        if update.sent_time_s>now_s+1e-6:reason='FUTURE_SOURCE_TIME'
        elif update.sent_time_s<self._last_valid_sent.get(peer,0.)-1e-6:reason='SOURCE_TIME_REGRESSION'
        elif now_s-update.sent_time_s>self.max_source_age_s+1e-6:reason='STALE_SOURCE'
        elif update.valid_until_s<now_s-1e-6:reason='EXPIRED'
        elif update.radius_m<self.peer_radii_m[peer]-1e-9:reason='UNDERSIZED_PEER_ENVELOPE'
        # Even an expired newer version revokes an older commitment: never fall
        # back to an obsolete plan merely because that plan's TTL is longer.
        self._records[peer]=dict(update=update,received_time_s=now_s,invalid_reason=reason)
        if reason is None:self._last_valid_sent[peer]=update.sent_time_s
        return dict(accepted=reason is None,reason=reason or 'ACCEPTED')

    def require_intents(self,*,now_s,until_s):
        self._time(now_s)
        if not math.isfinite(until_s) or until_s<now_s:raise ValueError('invalid planning horizon')
        reasons={};intents=[]
        for peer in sorted(self.peer_radii_m):
            record=self._records.get(peer)
            if record is None:reasons[peer]='MISSING';continue
            update=record['update'];reason=record['invalid_reason']
            if reason is None and now_s-update.sent_time_s>self.max_source_age_s+1e-6:reason='STALE_SOURCE'
            if reason is None and update.valid_until_s<until_s-1e-6:reason='INSUFFICIENT_HORIZON'
            if reason is not None:reasons[peer]=reason;continue
            copied=PeerTrajectoryUpdate.from_payload(update.to_payload())
            intents.append(PeerIntent(copied.trajectory,copied.radius_m,record['received_time_s'],copied.valid_until_s))
        if reasons:raise PeerIntentUnavailable(reasons)
        return tuple(intents)
