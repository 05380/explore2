#!/usr/bin/env python3
"""CPU replay/profile of observed maps captured in Isaac; no simulated training."""
import argparse,cProfile,dataclasses,hashlib,json,pstats,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot
from racer_rmappo.native_trajectory import VehicleLimits
from racer_rmappo.candidate_ppo import candidate_components


def replay(directory,index):
    r=json.loads((directory/'report.json').read_text());d=r['decisions'][index];task=r['task_config'];mc=task['map']
    frame=[f for f in r['frames'] if f['stamp']['episode_id']==d['episode_id'] and f['stamp']['time_s']<=d['time_s']+1e-8][-1]
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    with np.load(directory/frame['depth_evidence_path']) as a:
        snap=MapSnapshot(spec,d['episode_id'],int(a['map_revision_after']),float(a['time_s']),a['state_after'],a['sensor_seen_after'],a['trusted_launch'])
    rows=[t for t in r['trace'] if t['episode_id']==d['episode_id'] and t['time_s']<=d['time_s']+1e-8]
    if rows:state=rows[-1]
    else:state=dict(position_m=frame['position_m'],orientation_wxyz=frame['orientation_wxyz'],linear_velocity_mps=[0,0,0],yaw_rad=0.,up_z=1.)
    probe=SimpleNamespace(control_hz=20.,timing=SimpleNamespace(physics_time_s=d['time_s']),telemetry=lambda:state)
    mapper=SimpleNamespace(spec=spec,episode_id=snap.episode_id,revision=snap.revision,snapshot=lambda:snap)
    report=dict(frames=[frame],trace=[],plans=[],events=[],checks={})
    cls,_=candidate_components(task)
    env=cls(probe,task,mapper,lambda **kw:(_ for _ in ()).throw(AssertionError('CPU replay cannot acquire sensor data')),
        VehicleLimits.from_config(r['vehicle']),camera=r['config']['camera'],
        bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m']),report=report)
    return env


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--indices',type=int,nargs='+',default=[0,8,20]);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline',type=Path);p.add_argument('--profile',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for index in a.indices:
        env=replay(a.directory,index);before=env.mapper.snapshot().state.copy()
        profiler=cProfile.Profile();start=time.perf_counter()
        if a.profile:profiler.enable()
        obs=env.observe()
        if a.profile:
            profiler.disable();profiler.dump_stats(str(a.output/f'{index}.prof'))
            with (a.output/f'{index}_profile.txt').open('w') as out:pstats.Stats(profiler,stream=out).strip_dirs().sort_stats('cumulative').print_stats(25)
        elapsed=time.perf_counter()-start
        np.savez_compressed(a.output/f'{index}.npz',**obs.tensors)
        batch=dataclasses.asdict(obs.batch);(a.output/f'{index}_batch.json').write_text(json.dumps(batch,sort_keys=True))
        same=True
        if a.baseline:
            with np.load(a.baseline/f'{index}.npz') as old:same=all(np.array_equal(old[k],v) for k,v in obs.tensors.items())
            same &= (a.baseline/f'{index}_batch.json').read_text()==(a.output/f'{index}_batch.json').read_text()
        assert np.array_equal(before,env.mapper.snapshot().state)
        rows.append(dict(decision_index=index,wall_s=elapsed,profiled=a.profile,tensors_and_candidates_exact=bool(same)))
    result=dict(scope=__doc__,passed=all(r['tensors_and_candidates_exact'] for r in rows),records=rows,source_report_sha256=hashlib.sha256((a.directory/'report.json').read_bytes()).hexdigest())
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 2

if __name__=='__main__':raise SystemExit(main())
