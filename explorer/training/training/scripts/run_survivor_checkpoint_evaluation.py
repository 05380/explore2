#!/usr/bin/env python3
"""Evaluate an unchanged checkpoint with individual retirement on fixed maps."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
from racer_rmappo.evaluation_startup import NativeChildFailure, run_evaluation_with_startup_retry


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args();run=args.run.resolve()
    plan=json.loads((run/'evaluation_plan.json').read_text())
    gate=json.loads((run/'preflight/native_retirement_final/result.json').read_text())
    if not gate.get('passed'):
        parser.error('native retirement check must pass first')
    checkpoint=Path(plan['checkpoint'])
    if sha(checkpoint)!=plan['checkpoint_sha256']:
        parser.error('checkpoint hash changed')
    snapshot=run/'source_snapshot'
    if snapshot.exists():parser.error('refuse to overwrite an existing frozen evaluation')
    for folder in ('training/racer_rmappo','training/scripts','configs','third_party/OmniDrones'):
        shutil.copytree(ROOT/folder,snapshot/folder,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','runs','wandb'))
    manifest={str(p.relative_to(snapshot)):sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file()}
    write(run/'source_manifest.json',manifest)
    state=json.loads((run/'progress.json').read_text())
    state.update(status='running',pid=os.getpid(),started_at=utc(),phase='starting',jobs=[])
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        RACER_ISAAC_CACHE_SEED=str(run/'preflight/cache_seed'),MPLBACKEND='Agg',
        MPLCONFIGDIR=str(run/'visualization/mplcache'))
    reports=[];comparisons=[]

    def save_state():
        state['heartbeat_at']=utc();write(run/'progress.json',state)

    def run_child(name,command):
        log_path=run/(name+'.log')
        with log_path.open('w') as log:
            child=subprocess.Popen([str(v) for v in command],cwd=snapshot,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state.update(phase=name,child_pid=child.pid,current_log=str(log_path))
            state['jobs'].append(dict(name=name,pid=child.pid,command=[str(v) for v in command],started_at=utc()))
            save_state()
            while child.poll() is None:
                save_state();time.sleep(5)
            state['jobs'][-1].update(returncode=child.returncode,finished_at=utc())
            state['child_pid']=None;save_state()
            if child.returncode:
                raise NativeChildFailure(name,child.returncode,log_path)

    def compare(report,seed):
        baseline_path=Path(plan['baseline_run'])/'evaluations/update_000600'/f'map_{seed}.json'
        old=json.loads(baseline_path.read_text());mission=report['mission'];previous=old['mission']
        old_volume=old['coverage_diagnostics']['final_measurement']['explorable_volume_m3'][0]
        volume=report['coverage_diagnostics']['final_measurement']['explorable_volume_m3'][0]
        if abs(old_volume-volume)>1.e-5:
            raise ValueError('coverage denominator changed')
        if report['checkpoint_update']!=600 or report['episode_seconds']!=600:
            raise ValueError('checkpoint or mission deadline changed')
        ids={row['episode_ids'][0] for row in report['trajectory_samples']}
        if ids!={0}:raise ValueError('survivor evaluation joined reset episodes')
        row=dict(layout_seed=seed,baseline_coverage=previous['final_whole_map_coverage'],
            baseline_duration_s=previous['duration_s'],baseline_reason=previous['reason'],
            coverage=mission['final_whole_map_coverage'],duration_s=mission['duration_s'],reason=mission['reason'],
            surviving_agents=mission['surviving_agents'],lost_agents=mission['lost_agents'],
            recovery_success=mission['recovery_success'],strict_collision_free_success=mission['success'],
            coverage_at_first_failure=mission['coverage_at_first_failure'],
            post_failure_coverage_gain=(None if mission['coverage_at_first_failure'] is None else
                mission['final_whole_map_coverage']-mission['coverage_at_first_failure']),
            failure_time_s=mission['failure_time_s'],collision_events=len(report['collision_events']),
            explorable_volume_m3=volume,same_coverage_denominator=True,episode_ids=list(ids),
            report=str(run/'evaluations/update_000600'/f'map_{seed}.json'))
        return row

    def media():
        scripts=snapshot/'training/scripts'
        with (run/'media.log').open('a') as log:
            subprocess.run([sys.executable,str(scripts/'build_velocity_evaluation_viewer.py'),str(run)],
                env=env,stdout=log,stderr=log,check=True)

    save_state()
    try:
        for seed in plan['evaluation_layout_seeds']:
            dest=run/'evaluations/update_000600'/f'map_{seed}.json'
            dest.parent.mkdir(parents=True,exist_ok=True)
            command=[snapshot/'training/scripts/run_navrl_isaac_python.sh',
                snapshot/'training/scripts/evaluate_velocity_exploration.py','--config',run/'experiment.yaml',
                '--checkpoint',checkpoint,'--steps',plan['steps'],'--num-worlds','1','--single-mission',
                '--continue-survivors','--layout-seed',seed,'--seed','0','--output',dest]
            run_evaluation_with_startup_retry(run_child,f'eval_000600_{seed}',command,dest,attempts=2,
                retry_seconds=10.,on_retry=lambda event:write(run/f'startup_retry_{seed}.json',event))
            report=json.loads(dest.read_text())
            if not report.get('passed'):raise RuntimeError(f'evaluation failed: {dest}')
            reports.append(report);comparisons.append(compare(report,seed))
            state.update(completed_maps=len(reports),evaluation_count=len(reports),
                         latest_evaluation=comparisons[-1]);save_state()
            write(run/'comparison.json',dict(passed=True,complete=len(reports)==len(plan['evaluation_layout_seeds']),
                collision_protocol='individual_retirement_v1',checkpoint=str(checkpoint),maps=comparisons,
                mean_coverage=mean(r['coverage'] for r in comparisons),
                baseline_mean_coverage=mean(r['baseline_coverage'] for r in comparisons),
                recovery_success_rate=mean(r['recovery_success'] for r in comparisons),
                strict_collision_free_success_rate=mean(r['strict_collision_free_success'] for r in comparisons)))
            media()
            print(json.dumps(comparisons[-1],ensure_ascii=False),flush=True)
        if sha(checkpoint)!=plan['checkpoint_sha256']:
            raise RuntimeError('checkpoint changed during evaluation')
        if not all(sha(snapshot/p)==digest for p,digest in manifest.items()):
            raise RuntimeError('frozen evaluation source changed')
        state.update(status='completed',phase='completed',finished_at=utc(),
                     checkpoint_unchanged=True,frozen_source_unchanged=True);save_state();media()
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),finished_at=utc());save_state();raise


if __name__=='__main__':main()
