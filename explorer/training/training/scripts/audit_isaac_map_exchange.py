#!/usr/bin/env python3
"""Replay depth and independently reconstruct delivered source-map layers.

Does not use SourceMapInbox or LocalMapPublisher for its reference merger.
Checks every transmitted tile against the source's raw-depth reconstruction,
every receipt, and every receiver snapshot, including the delayed cycle.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
from audit_isaac_shared_depth import audit as audit_shared_depth


def audit(directory, *, audit_sensors=True):
    native=json.loads((directory/'report.json').read_text());r=json.loads((directory/'map_exchange.json').read_text())
    checks={'native_exchange_enabled':native['map_sharing'] and not native['ppo_connected']}
    if audit_sensors:checks['full_shared_depth_audit']=audit_shared_depth(directory)['passed']
    else:
        a=json.loads((directory/'shared_depth_audit.json').read_text())
        checks['saved_shared_depth_audit']=a['passed'] and a['report_sha256']==hashlib.sha256((directory/'report.json').read_bytes()).hexdigest()
    names=('drone_0','drone_1');mc=native['task_config']['map'];sc=native['task_config']['sensor'];camera=native['config']['camera']
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    mappers={n:ObservedVoxelMap(spec,'shared_probe_0') for n in names}
    for m in mappers.values():m.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m'])
    prior=mappers[names[0]].trusted_launch.copy()
    locals_={n:json.loads((directory/n/'report.json').read_text()) for n in names}
    expected={} # source + revision -> raw-depth cumulative evidence
    layers={n:{} for n in names};seen_union={n:np.zeros(spec.shape,bool) for n in names};revisions={n:0 for n in names}
    novelty={n:0 for n in names};counts=Counter();end=0;payload_exact=True;receipts_exact=True;maps_exact=True;coverage_exact=True
    def reference(name):
        free=prior.copy();uncertain=np.zeros(spec.shape,bool);occupied=np.zeros(spec.shape,bool)
        for (_,tile),(_,_,seen,odds) in layers[name].items():
            lo=np.array(tile)*4;shape=seen.shape;sl=tuple(slice(int(a),int(a+b)) for a,b in zip(lo,shape))
            free[sl] |= seen & (odds <= -.2);uncertain[sl] |= seen & (odds > -.2) & (odds < .6);occupied[sl] |= seen & (odds >= .6)
        state=np.full(spec.shape,-1,np.int8);state[free]=0;state[uncertain]=-1;state[occupied]=1
        return state
    for seq,cycle in enumerate(r['cycles']):
        checks[f'cycle_{seq}_alignment']=seq==cycle['sequence'] and cycle['time_s']==native['capture_pairs'][seq]['time_s'] and cycle['event_start']==end
        at=cycle['time_s']
        for n,m in mappers.items():
            frame=locals_[n]['frames'][seq]
            with np.load(directory/n/frame['depth_evidence_path']) as d:
                m.fuse(d['depth'],d['position'],d['orientation_wxyz'],camera,FrameStamp(**frame['stamp']),kind=sc['kind'],stride=sc['pixel_stride'])
            expected[n,m.revision]=(m.sensor_seen.copy(),m.log_odds.copy(),m.time_s)
        event_slice=r['events'][cycle['event_start']:cycle['event_end']]
        for e in event_slice:
            p=e['payload'];name=e['receiver'];source=p['source_id'];version=p['revision'];tile=tuple(p['tile'])
            key=(source,tile);shape=tuple(p['shape']);lo=np.array(tile)*4;sl=tuple(slice(int(a),int(a+b)) for a,b in zip(lo,shape))
            local_seen,local_odds,source_time=expected[source,version]
            seen=np.asarray(p['sensor_seen'],bool).reshape(shape);odds=np.asarray(p['log_odds'],np.float32).reshape(shape)
            payload_exact &= (p['schema']=='source_map_chunk_v1' and p['fusion']=='local_clipped_log_odds_v1' and p['episode_id']=='shared_probe_0'
                and p['spec']==dict(origin=list(spec.origin),shape=list(spec.shape),resolution=spec.resolution,frame_id=spec.frame_id)
                and p['tile_shape']==[4,4,4] and shape==tuple(min(4,n-a) for n,a in zip(spec.shape,lo))
                and source_time==p['collected_time_s'] and np.array_equal(seen,local_seen[sl]) and np.array_equal(odds,local_odds[sl])
                and e['now_s']==at and source_time<=at and ((e['kind']=='local')==(source==name)))
            previous=layers[name].get(key)
            reason='replaced' if previous is None or version>previous[0] else ('duplicate' if version==previous[0] else 'stale')
            new=0
            if reason=='replaced':
                new=int(np.count_nonzero(seen & ~seen_union[name][sl] & ~prior[sl]));seen_union[name][sl] |= seen
                layers[name][key]=(version,source_time,seen.copy(),odds.copy());revisions[name]+=1;novelty[name]+=new
            receipt=dict(accepted=reason=='replaced',reason=reason,revision=revisions[name],newly_available_nonprior_voxels=new,exploration_reward=0.)
            receipts_exact &= receipt==e['result'];counts[reason]+=1
        end=cycle['event_end']
        for name,item in cycle['maps'].items():
            with np.load(directory/item['path']) as d:
                maps_exact &= np.array_equal(d['state'],reference(name)) and np.array_equal(d['sensor_seen'],seen_union[name]) and np.array_equal(d['trusted_launch'],prior) and int(d['revision'])==revisions[name]
            actual=int(np.count_nonzero(seen_union[name] & ~prior))
            maps_exact &= actual==item['measured_nonprior_voxels'] and item['revision']==revisions[name]
            # Only cycle 1 has withheld peer updates. Source-local updates still arrive.
            for source in names:
                want_version=seq if seq==1 and source!=name else seq+1
                want_seen,_,_=expected[source,want_version]
                arrived=np.zeros(spec.shape,bool)
                for (s,tile),(_,_,seen,_) in layers[name].items():
                    if s!=source:continue
                    lo=np.array(tile)*4;sl=tuple(slice(int(a),int(a+b)) for a,b in zip(lo,seen.shape));arrived[sl] |= seen
                coverage_exact &= np.array_equal(arrived,want_seen)
    union=np.logical_or.reduce([m.sensor_seen for m in mappers.values()]) & ~prior
    local_counts={n:int(np.count_nonzero(m.sensor_seen & ~prior)) for n,m in mappers.items()}
    checks.update(cycles_complete=len(r['cycles'])==41 and end==len(r['events']),all_payloads_exact_raw_depth=bool(payload_exact),
        all_receipts_independently_replayed=bool(receipts_exact),all_merged_snapshots_exact=bool(maps_exact),only_delivered_source_coverage=bool(coverage_exact),
        no_duplicate_novelty=all(x==int(union.sum()) for x in novelty.values()),duplicates_and_stale_seen=counts['duplicate']>0 and counts['stale']>0,
        final_union_recovered=all(np.array_equal(seen_union[n] & ~prior,union) for n in names),
        metrics_exact=r['metrics']['local_nonprior_voxels']==local_counts and r['metrics']['team_union_nonprior_voxels']==int(union.sum()) and r['metrics']['receipts']==dict(counts),
        diagnostic_checks_passed=r['passed'] and all(r['checks'].values()))
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},metrics=dict(local_nonprior_voxels=local_counts,team_union_nonprior_voxels=int(union.sum()),
        cross_source_overlap=sum(local_counts.values())-int(union.sum()),receipts=dict(counts),frames=82),
        scope='static map exchange verified from raw Isaac depth; no online planning or PPO collaboration',
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),report_sha256=hashlib.sha256((directory/'map_exchange.json').read_bytes()).hexdigest())
    (directory/'map_exchange_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--reuse-sensor-audit',action='store_true');a=p.parse_args()
    r=audit(a.directory,audit_sensors=not a.reuse_sensor_audit);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
