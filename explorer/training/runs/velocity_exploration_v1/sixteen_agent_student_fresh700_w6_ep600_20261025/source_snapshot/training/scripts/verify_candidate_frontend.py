#!/usr/bin/env python3
"""Check optimized queries against scalar DDA on recorded Isaac map snapshots.

Each observation starts with fresh policy history at the recorded pose/map.
This proves equality of replay inputs; it is not live training or a replay of
an entire flight's policy state. Physics/depth fusion are not run here.
"""
import argparse,dataclasses,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from profile_candidate_frontend import replay
from racer_rmappo import active_observation,exploration_mission
from racer_rmappo.exploration_mapping import ray_cells,UNKNOWN,OCCUPIED


def scalar_reference(spec,state,starts,ends):
    result=set()
    for start,end in zip(starts,ends):
        for cell in ray_cells(spec,start,end):
            if state[cell]==OCCUPIED:break
            if state[cell]==UNKNOWN:
                result.add(cell);break
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--evidence-root',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cases=[(a.evidence_root/'vector4_128_v2'/f'env_{i}',j) for i in range(4) for j in (0,8,20)]
    cases += [(a.evidence_root/'east120',j) for j in (0,30,60,95)]
    originals=[m.first_unknown_cells_batched for m in (active_observation,exploration_mission)];records=[]
    for number,(directory,index) in enumerate(cases):
        results=[];times=[]
        try:
            for reference in (True,False):
                for module,original in zip((active_observation,exploration_mission),originals):
                    module.first_unknown_cells_batched=scalar_reference if reference else original
                env=replay(directory,index);before=env.mapper.snapshot().state.copy();started=time.perf_counter();obs=env.observe();times.append(time.perf_counter()-started)
                assert np.array_equal(before,env.mapper.snapshot().state)
                results.append(obs)
            old,new=results
            checks={k:np.array_equal(old.tensors[k],new.tensors[k]) for k in old.tensors}
            checks['candidate_batch']=dataclasses.asdict(old.batch)==dataclasses.asdict(new.batch)
            np.savez_compressed(a.output/f'case_{number:02d}.npz',**{'scalar_'+k:v for k,v in old.tensors.items()},**new.tensors)
            (a.output/f'case_{number:02d}_batch.json').write_text(json.dumps(dataclasses.asdict(new.batch),sort_keys=True)+'\n')
            row=dict(directory=str(directory),decision_index=index,checks={k:bool(v) for k,v in checks.items()},
                scalar_wall_s=times[0],batched_wall_s=times[1],speedup=times[0]/times[1],
                source_report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest())
            records.append(row);print(json.dumps(dict(case=number,passed=all(checks.values()),speedup=row['speedup'])),flush=True)
        finally:
            for module,original in zip((active_observation,exploration_mission),originals):module.first_unknown_cells_batched=original
    files=[Path(__file__),Path(__file__).with_name('profile_candidate_frontend.py'),*sorted((Path(__file__).parents[1]/'racer_rmappo').glob('*.py'))]
    scalar=sum(r['scalar_wall_s'] for r in records);batched=sum(r['batched_wall_s'] for r in records)
    result=dict(scope=__doc__,passed=all(all(r['checks'].values()) for r in records),records=records,
        total_scalar_s=scalar,total_batched_s=batched,speedup=scalar/batched,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=result['passed'],cases=len(records),speedup=result['speedup'])))
    return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
