#!/usr/bin/env python3
"""Finish scaling review, choose 4/8 worlds, then resume an authorized total budget.

Freeze all future code now. Never interrupt the running comparison, promote
benchmark-trained weights, or launch training after a failed prerequisite.
After the exact training budget and audits, run fixed parent/final evaluations.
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
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.scaling_selection import review_completed_checkpoint,validate_scaling_evidence,resize_learner,sha


def save(path,value):
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def identity(pid):
    try:
        fields=Path(f'/proc/{int(pid)}/stat').read_text().rsplit(') ',1)[1].split()
        if fields[0]=='Z':return None
        return dict(pid=int(pid),start_ticks=fields[19],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except FileNotFoundError:return None


def prerequisite_ready(state):
    if state['stage'] in ('review_required','stopped_at_case_boundary'):
        raise RuntimeError('scaling did not complete successfully; continuation is blocked for review')
    return state['stage']=='comparison_complete' and not state['active_native_jobs']


def mirror_training_status(state,current):
    """Read the final child snapshot too: it can finish between polling ticks."""
    for key in ('stage','saved_total_steps','saved_new_steps','active_native_jobs',
                'latest_checkpoint','native_pid','independently_audited_steps'):
        if key in current:state[key]=current[key]


def mirror_evaluation_status(state,current):
    state.update(evaluation_stage=current['stage'],evaluation_case=current.get('case'),
                 active_native_jobs=current['active_native_jobs'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scaling-run','parent-run','output','training-output','evaluation-output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--total-steps',type=int,default=19968);args=p.parse_args()
    scaling,parent,out,train,evaluation=[x.resolve() for x in (args.scaling_run,args.parent_run,args.output,args.training_output,args.evaluation_output)]
    parent_state=json.loads((parent/'status.json').read_text());checkpoint=Path(parent_state['latest_checkpoint']).resolve()
    parent_review=review_completed_checkpoint(checkpoint)
    if args.total_steps%768 or args.total_steps<=parent_review['saved_train_steps']:
        raise ValueError('larger exact 768-step total budget required')
    if train.exists() or evaluation.exists():raise FileExistsError('continuation/evaluation output must be new')
    out.mkdir(parents=True,exist_ok=False);frozen=out/'frozen/training'
    for relative in ('training/racer_rmappo','training/scripts','configs'):
        shutil.copytree(ROOT/relative,frozen/relative,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (frozen/'third_party').symlink_to(ROOT/'third_party',target_is_directory=True)
    sources={str(p.relative_to(frozen)):sha(p) for p in frozen.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')}
    save(out/'frozen_sources.json',sources);save(out/'parent_review.json',parent_review)
    previous=json.loads((scaling/'status.json').read_text());expected_driver=identity(previous['driver_pid'])
    protocol=dict(scope=__doc__,parent_checkpoint=str(checkpoint),parent_sha256=sha(checkpoint),
        initial_train_steps=parent_review['saved_train_steps'],total_steps=args.total_steps,
        new_steps=args.total_steps-parent_review['saved_train_steps'],samples_per_update=768,
        planned_new_updates=(args.total_steps-parent_review['saved_train_steps'])//768,
        scaling_run=str(scaling),scaling_driver_identity=expected_driver,training_output=str(train),evaluation_output=str(evaluation),
        source_root=str(frozen),world_selection='8 only if all predeclared throughput/late-sample/pose-choice/truncation/GPU gates pass; otherwise 4',
        eight_world_gates=dict(min_speedup=1.15,min_late_fraction_ratio=.8,min_pose_choice_throughput_ratio=1.,
            max_extra_unused_peer_seconds_per_sample=.05,max_sampled_gpu_mib=20000),
        teacher_enabled=False,scene_reward_sensor_safety_unchanged=True,
        parent_learner_adam_rng_preserved=True,benchmark_weights_never_promoted=True,
        evaluation='rule, original parent, final checkpoint; same scene and 120-decision greedy protocol')
    save(out/'protocol.json',protocol)
    state=dict(stage='waiting_for_scaling',queue_pid=os.getpid(),planned_total_steps=args.total_steps,
        saved_total_steps=parent_review['saved_train_steps'],planned_new_steps=protocol['new_steps'],
        active_native_jobs=False,training_started=False,training_complete=False,selected_worlds=None,
        scaling_run=str(scaling),training_output=str(train),evaluation_output=str(evaluation))
    save(out/'status.json',state);child=None;started=time.monotonic()
    try:
        while True:
            if (out/'CANCEL').exists():
                state.update(stage='cancelled_before_training');save(out/'status.json',state);return
            current=json.loads((scaling/'status.json').read_text())
            state.update(prerequisite_stage=current['stage'],prerequisite_case=current.get('case'))
            save(out/'status.json',state)
            if prerequisite_ready(current):
                # Wait for the original owned driver to release its resources.
                if expected_driver is None or identity(expected_driver['pid'])!=expected_driver:break
            elif expected_driver is not None and identity(expected_driver['pid'])!=expected_driver:
                raise RuntimeError('scaling driver disappeared before publishing completion')
            if time.monotonic()-started>6*3600:raise TimeoutError('scaling prerequisite exceeded six hours')
            time.sleep(10)
        if sha(checkpoint)!=protocol['parent_sha256']:raise ValueError('parent model changed while queued')
        if any(sha(frozen/name)!=digest for name,digest in sources.items()):raise ValueError('queued source changed')
        selection,evidence=validate_scaling_evidence(scaling,checkpoint)
        save(out/'parallel_selection.json',dict(selection,evidence_sha256=evidence))
        worlds=selection['worlds'];pilot=scaling/('world8_steps96' if worlds==8 else 'world4_steps192')
        continuation_checkpoint=checkpoint;review=parent_review
        if worlds==8:
            continuation_checkpoint=out/'resized_8world_learner.pt'
            review=resize_learner(checkpoint,8,continuation_checkpoint,selection,evidence)
        save(out/'resume_review.json',review)
        state.update(stage='waiting_for_resources',selected_worlds=worlds);save(out/'status.json',state)
        resource_start=time.monotonic()
        while True:
            if (out/'CANCEL').exists():
                state.update(stage='cancelled_before_training');save(out/'status.json',state);return
            free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
            if free>=(14000 if worlds==8 else 10000) and memory['MemAvailable']>=20*1024**2:break
            if time.monotonic()-resource_start>3600:raise TimeoutError('resources not available after one hour')
            time.sleep(10)
        command=[sys.executable,'-u',str(frozen/'training/scripts/run_vector_long_training.py'),
            '--pilot',str(pilot),'--resume-from',str(continuation_checkpoint),'--resume-review',str(out/'resume_review.json'),
            '--total-steps',str(args.total_steps),'--num-envs',str(worlds),'--history-parent-checkpoint',str(checkpoint),'--output',str(train)]
        save(out/'training_command.json',command)
        with (out/'training_driver.log').open('w') as log:
            child=subprocess.Popen(command,cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
            state.update(stage='training_starting',training_started=True,driver_pid=child.pid);save(out/'status.json',state)
            while child.poll() is None:
                progress=train/'status.json'
                if progress.exists():
                    current=json.loads(progress.read_text())
                    mirror_training_status(state,current)
                save(out/'status.json',state)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:pass
        if child.returncode:raise RuntimeError('continuation failed; no automatic retry or evaluation')
        final=json.loads((train/'status.json').read_text())
        mirror_training_status(state,final)
        if final['stage']!='training_budget_complete_evaluation_pending' or final['saved_total_steps']!=args.total_steps:
            state.update(stage=final['stage']);save(out/'status.json',state);return
        review_completed_checkpoint(Path(final['latest_checkpoint']))
        state.update(stage='evaluating',training_complete=True);save(out/'status.json',state)
        command=[sys.executable,'-u',str(frozen/'training/scripts/review_task_completion_checkpoints.py'),
            '--training-run',str(train),'--output',str(evaluation)]
        save(out/'evaluation_command.json',command)
        with (out/'evaluation_driver.log').open('w') as log:
            child=subprocess.Popen(command,cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                progress=evaluation/'status.json'
                if progress.exists():
                    current=json.loads(progress.read_text());mirror_evaluation_status(state,current)
                    save(out/'status.json',state)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:pass
        if child.returncode:raise RuntimeError('evaluation driver failed; preserve results')
        result=json.loads((evaluation/'status.json').read_text())
        mirror_evaluation_status(state,result)
        state.update(stage='complete' if result['all_native_and_audits_passed'] else 'complete_with_evaluation_failures',
            evaluation_complete=True,active_native_jobs=False,evaluation_results=result['results'])
        save(out/'status.json',state)
    except BaseException:
        state.update(stage='review_required',error=traceback.format_exc())
        if child is not None and child.poll() is None and train.exists() and not state['training_complete']:
            (train/'STOP_AFTER_SEGMENT').write_text('Continuation supervisor interrupted; stop at audited segment boundary.\n')
        save(out/'status.json',state);raise


if __name__=='__main__':main()
