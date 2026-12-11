"""Deterministic delivery fixture for the same-world Isaac depth diagnostic.

JSON serialization models a message boundary, not a real network. Cycle 1 is
held; cycle 2 arrives first, then the held old packets; every cycle replays a
packet twice. Local sensor maps remain separate and never fuse received maps.
"""
from collections import Counter
from dataclasses import asdict
import json
import numpy as np
from .map_exchange import LocalMapPublisher,SourceMapInbox


class MapExchangeDiagnostic:
    def __init__(self,mappers,directory):
        self.mappers,self.directory = mappers,directory
        self.publishers={name:LocalMapPublisher(name,m) for name,m in mappers.items()}
        self.inboxes={name:SourceMapInbox(m.spec,m.episode_id,list(mappers),m.trusted_launch) for name,m in mappers.items()}
        self.events=[];self.cycles=[];self.held=[]
        (directory/'merged_maps').mkdir()

    def _deliver(self,receiver,packet,at,kind):
        packet=json.loads(json.dumps(packet,allow_nan=False))
        receipt=self.inboxes[receiver].receive(packet,sender_id=packet['source_id'],now_s=at)
        self.events.append(dict(receiver=receiver,now_s=at,kind=kind,payload=packet,result=asdict(receipt)))

    def capture(self,sequence,at):
        start=len(self.events)
        packets={name:p.packets() for name,p in self.publishers.items()}
        for name,group in packets.items():
            for p in group:self._deliver(name,p,at,'local')
        cross=[(receiver,p) for receiver in self.inboxes for source,group in packets.items() if source!=receiver for p in group]
        if sequence==1:self.held=cross
        else:
            for receiver,p in cross:self._deliver(receiver,p,at,'peer')
        if sequence==2:
            for receiver,p in self.held:self._deliver(receiver,p,at,'delayed_old')
            self.held=[]
        if sequence!=1:
            for receiver in self.inboxes:
                group=[p for target,p in cross if target==receiver]
                if group:self._deliver(receiver,group[0],at,'duplicate')
        saved={}
        for name,inbox in self.inboxes.items():
            snap=inbox.snapshot();relative=f'merged_maps/{name}_{sequence:05d}.npz'
            np.savez_compressed(self.directory/relative,state=snap.state,sensor_seen=snap.sensor_seen,trusted_launch=snap.trusted_launch,revision=snap.revision,time_s=snap.time_s)
            saved[name]=dict(path=relative,revision=snap.revision,measured_nonprior_voxels=int(np.count_nonzero(snap.sensor_seen & ~snap.trusted_launch)))
        self.cycles.append(dict(sequence=sequence,time_s=at,event_start=start,event_end=len(self.events),maps=saved))

    def finish(self):
        counts=Counter(e['result']['reason'] for e in self.events)
        local=[m.sensor_seen & ~m.trusted_launch for m in self.mappers.values()]
        union=np.logical_or.reduce(local)
        union_count=int(union.sum());local_sum=sum(int(s.sum()) for s in local)
        final={name:int(np.count_nonzero(i.snapshot().sensor_seen & ~i.trusted_launch)) for name,i in self.inboxes.items()}
        checks=dict(all_sources_recovered=all(n==union_count for n in final.values()),duplicates_exercised=counts['duplicate']>0,
            stale_exercised=counts['stale']>0,no_receive_reward=all(e['result']['exploration_reward']==0 for e in self.events),
            per_receiver_novelty_once=all(sum(e['result']['newly_available_nonprior_voxels'] for e in self.events if e['receiver']==name)==union_count for name in self.inboxes))
        report=dict(schema='shared_map_exchange_diagnostic_v1',passed=all(checks.values()),checks=checks,events=self.events,cycles=self.cycles,
            metrics=dict(receipts=dict(counts),local_nonprior_voxels={n:int(x.sum()) for n,x in zip(self.mappers,local)},local_sum=local_sum,team_union_nonprior_voxels=union_count,
                duplicated_between_sources=local_sum-union_count,receiver_nonprior_voxels=final,
                peer_payload_bytes=sum(len(json.dumps(e['payload'],separators=(',',':')).encode()) for e in self.events if e['kind']!='local')),
            scope='static source-owned evidence; deterministic in-process serialized delivery; no planner/PPO consumption or exploration reward',
            team_union_visibility='audit metric only; each receiver sees only delivered packets')
        (self.directory/'map_exchange.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
