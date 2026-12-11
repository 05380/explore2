#!/usr/bin/env python3
"""Matched frozen-policy native collectors; no PPO updates or swarm claim.

Run in an immutable training tree. Separate per-worker action generators make
worker 0/1 execute the same actions at 2, 3 and 4 workers. Startup, collection,
and shutdown are timed separately. All recorded depths remain auditable.
"""
import argparse,copy,hashlib,json,os,socket,subprocess,sys,tempfile,time,traceback
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np
import torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from train_candidate_parallel import receive,observation,json_write
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest
from racer_rmappo.candidate_policy import stack_observations


def run(a):
    a.output.mkdir(parents=True,exist_ok=False)
    task=yaml.safe_load(a.task_config.read_text());torch.set_num_threads(2)
    model,_=load_checkpoint(a.checkpoint);model.eval();digest=parameter_digest(model)
    rng=[torch.Generator().manual_seed(29+i) for i in range(a.workers)]
    processes=[];connections=[];listeners=[];logs=[];observers=[];records=[]
    result=dict(status='starting',passed=False,workers=a.workers,steps_per_worker=a.steps,
        training_updates=0,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        scope=__doc__,pid=os.getpid())
    json_write(a.output/'status.json',result);started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='racer_bench_') as sockets:
        try:
            for i in range(a.workers):
                settings=dict(workers=a.workers,steps_per_worker=a.steps,worker_id=i,total_steps=a.workers*a.steps,record_depth=True)
                worker=copy.deepcopy(task);worker['parallel_collection']=settings
                cfg=ROOT/'configs'/f'benchmark_worker_{a.workers}_{i}.yaml';cfg.write_text(yaml.safe_dump(worker,sort_keys=False))
                address=str(Path(sockets)/f'w{i}.sock');listener=Listener(address,family='AF_UNIX');listener._listener._socket.settimeout(1.)
                listeners.append(listener);stream=(a.output/f'worker_{i}.log').open('w');logs.append(stream)
                cmd=[sys.executable,'-u',str(ROOT/'training/scripts/diagnose_isaac_native_planner.py'),'--headless','--case','candidate_collector',
                    '--config',str(ROOT/'configs/isaac_single.yaml'),'--vehicle-config',str(ROOT/'configs/exploration_v3_vehicle.yaml'),
                    '--task-config',str(cfg),'--collector-socket',address,'--worker-id',str(i),'--record-depth','--output',str(a.output/f'worker_{i}')]
                processes.append(subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT))
            deadline=time.monotonic()+480.
            for i,listener in enumerate(listeners):
                while True:
                    if processes[i].poll() is not None:raise RuntimeError(f'worker {i} exited during startup')
                    if time.monotonic()>deadline:raise TimeoutError('startup')
                    try:c=listener.accept();break
                    except socket.timeout:continue
                connections.append(c);msg=receive(c,processes[i]);assert msg['kind']=='READY' and msg['worker_id']==i
                observers.append(observation(msg['observation']))
            result['startup_wall_s']=time.perf_counter()-started;result['status']='collecting';json_write(a.output/'status.json',result)
            begin=time.perf_counter()
            for step in range(a.steps):
                tick=time.perf_counter()
                with torch.no_grad():d,_=model(stack_observations(observers,'cpu'))
                actions=[int(torch.multinomial(d.probs[i].cpu(),1,generator=rng[i])) for i in range(a.workers)]
                for i,c in enumerate(connections):c.send(dict(kind='STEP',sequence=step,policy_version=0,action=actions[i],batch_id=observers[i].batch.batch_id))
                responses=[receive(c,p) for c,p in zip(connections,processes)]
                if any(r['terminated'] or r['truncated'] for r in responses):raise RuntimeError('unexpected episode end in benchmark')
                observers=[observation(r['observation']) for r in responses]
                records.append(dict(step=step,wall_s=time.perf_counter()-tick,actions=actions))
                if (step+1)%8==0:
                    result.update(completed_steps=(step+1)*a.workers,collection_wall_s=time.perf_counter()-begin)
                    json_write(a.output/'status.json',result);print(json.dumps(result),flush=True)
            result['collection_wall_s']=time.perf_counter()-begin
            for c in connections:c.send(dict(kind='STOP'))
            stopped=[receive(c,p,180.) for c,p in zip(connections,processes)]
            codes=[p.wait(timeout=180.) for p in processes]
            result.update(exit_codes=codes,workers_passed=all(r['passed'] for r in stopped),model_unchanged=parameter_digest(model)==digest)
            result['passed']=all(code==0 for code in codes) and result['workers_passed'] and result['model_unchanged']
            result['status']='complete' if result['passed'] else 'failed'
        except BaseException:
            result['status']='failed';result['exception']=traceback.format_exc();traceback.print_exc()
        finally:
            for c in connections:c.close()
            for p in processes:
                if p.poll() is None:
                    p.terminate()
                    try:p.wait(timeout=20.)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
            for listener in listeners:listener.close()
            for stream in logs:stream.close()
    result.update(wall_s_including_start_stop=time.perf_counter()-started,ticks=records)
    if result.get('collection_wall_s'):result['samples_per_collection_second']=len(records)*a.workers/result['collection_wall_s']
    json_write(a.output/'summary.json',result);json_write(a.output/'status.json',{k:v for k,v in result.items() if k!='ticks'})
    return 0 if result['passed'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,choices=[2,3,4],required=True)
    p.add_argument('--steps',type=int,default=48);p.add_argument('--task-config',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raise SystemExit(run(a))
