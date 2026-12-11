#!/usr/bin/env python3
"""Sequential 8-world smoke test then matched-batch 4/8-world scaling trials.

Each case copies the same learner, Adam and RNG into fresh physics, with its
own benchmark-only counter. Production checkpoints and budgets are unchanged.
Keep real depth, audits, resources and failed cases; no automatic long training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def resources():
    row=dict(time_unix=time.time(),disk_free_gib=shutil.disk_usage(ROOT).free/1024**3)
    info={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    row.update(available_memory_gib=info['MemAvailable']/1024**2,swap_used_gib=(info['SwapTotal']-info['SwapFree'])/1024**2)
    try:
        output=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
        used,util=output.strip().split(',');row.update(gpu_used_mib=int(used),gpu_utilization_percent=int(util))
    except (subprocess.SubprocessError,ValueError):row['gpu_used_mib']=None
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    checkpoint=args.checkpoint.resolve();out=args.output.resolve()
    if not checkpoint.is_file():raise ValueError('checkpoint missing')
    if shutil.disk_usage(ROOT).free<12*1024**3:raise RuntimeError('need 12 GiB for bounded experiment and reserve')
    out.mkdir(parents=True,exist_ok=False);frozen=out/'frozen/training'
    for relative in ['training/racer_rmappo','training/scripts','configs']:
        shutil.copytree(ROOT/relative,frozen/relative,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (frozen/'third_party').symlink_to(ROOT/'third_party',target_is_directory=True)
    hashes={str(p.relative_to(frozen)):hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.rglob('*')
        if p.is_file() and p.suffix in ('.py','.yaml')}
    save(out/'frozen_sources.json',hashes)
    cases=[('smoke8',8,16,2),('world4_steps192',4,192,2),('world8_steps96',8,96,2)]
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    save(out/'protocol.json',dict(scope=__doc__,checkpoint=str(checkpoint),parent_sha256=digest,
        cases=cases,benchmark_sample_budget=3328,production_steps_added=0,episode_steps=120,
        epochs=4,minibatch=128,same_reward_sensor_safety=True,source_root=str(frozen),
        full_cases_batch=768,full_cases_updates=2,statistical_replicates=1,
        caveat='Descriptive throughput test; no matched trajectories or learning improvement claim.'))
    status=dict(stage='prepared',driver_pid=os.getpid(),active_native_jobs=False,results=[],production_steps_added=0)
    save(out/'status.json',status)
    try:
        for name,worlds,steps,updates in cases:
            if (out/'STOP_AFTER_CASE').exists():
                status.update(stage='stopped_at_case_boundary');save(out/'status.json',status);return
            if shutil.disk_usage(ROOT).free<8*1024**3:raise RuntimeError('disk reserve reached')
            directory=out/name
            command=[sys.executable,'-u',str(frozen/'training/scripts/train_vector_candidate_pilot.py'),
                '--config',str(frozen/'configs/exploration_v5_task_completion_isaac.yaml'),
                '--task-config',str(frozen/'configs/exploration_v5_task_completion.yaml'),
                '--num-envs',str(worlds),'--steps',str(steps),'--updates',str(updates),'--episode-steps','120',
                '--benchmark-from',str(checkpoint),'--output',str(directory)]
            save(out/(name+'_command.json'),command);began=time.monotonic()
            with (out/(name+'.log')).open('w') as log, (out/(name+'_resources.jsonl')).open('w') as resource_log:
                child=subprocess.Popen(command,cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
                status.update(stage='native_benchmark',case=name,native_pid=child.pid,active_native_jobs=True)
                save(out/'status.json',status)
                while child.poll() is None:
                    sample=resources();resource_log.write(json.dumps(sample)+'\n');resource_log.flush()
                    # Only terminate this owned diagnostic child at an actual
                    # resource floor; preserve partial evidence for inspection.
                    if sample['disk_free_gib']<4 or sample['available_memory_gib']<1:
                        child.terminate();child.wait(timeout=60);raise RuntimeError('diagnostic resource floor reached')
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:pass
            execution=dict(exit_code=child.returncode,native_shutdown_returned='ISAAC_NATIVE_SHUTDOWN_RETURNED' in
                (out/(name+'.log')).read_text(errors='replace'),process_wall_s=time.monotonic()-began)
            save(directory/'execution.json',execution)
            status.update(stage='auditing',active_native_jobs=False);save(out/'status.json',status)
            if execution['exit_code']!=0 or not execution['native_shutdown_returned']:
                raise RuntimeError(name+' native execution failed; later cases are not started')
            audit=[sys.executable,str(frozen/'training/scripts/audit_vector_candidate_ppo.py'),str(directory),'--source-root',str(frozen)]
            with (out/(name+'_audit.log')).open('w') as log:
                audit_code=subprocess.run(audit,cwd=frozen,stdout=log,stderr=subprocess.STDOUT).returncode
            report=json.loads((directory/'report.json').read_text())
            status['results'].append(dict(case=name,**execution,audit_exit_code=audit_code,metrics=report.get('metrics'),
                initial_parameter_sha256=report.get('initial_parameter_sha256')))
            save(out/'status.json',status)
            if audit_code:raise RuntimeError(name+' independent audit failed')
            if name!='smoke8':
                reviewed=json.loads((directory/'vector_ppo_audit.json').read_text())
                if not reviewed['timeout_successor_tensor_replay']:raise RuntimeError(name+' lacks audited reset transitions')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=digest:raise RuntimeError('parent checkpoint changed')
        with (out/'summary.log').open('w') as log:
            subprocess.run([sys.executable,str(frozen/'training/scripts/summarize_vector_scaling.py'),str(out)],
                cwd=frozen,stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(stage='comparison_complete',active_native_jobs=False,parent_checkpoint_unchanged=True)
        save(out/'status.json',status)
    except BaseException:
        status.update(stage='review_required',active_native_jobs=False,error=traceback.format_exc())
        save(out/'status.json',status);raise


if __name__=='__main__':main()
