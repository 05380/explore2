#!/usr/bin/env python3
"""Wait for an explicitly stopped segment, then finish a smaller total budget.

Does not signal any process or change active frozen sources. The old driver
must stop via STOP_AFTER_SEGMENT after its normal independent native audit.
A failed/interrupted old run is never automatically resumed by this queue.
"""
import argparse,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def process_running(pid):
    try:return Path(f'/proc/{int(pid)}/stat').read_text().rsplit(') ',1)[1][0]!='Z'
    except FileNotFoundError:return False


def completed_boundary(active,target):
    """Require a clean, independently audited checkpoint, never a partial one."""
    state=json.loads((active/'status.json').read_text())
    if state['stage']=='failed_requires_review':raise RuntimeError('old run failed; explicit review required, queue will not resume it')
    if state['stage']!='stopped_at_saved_segment_boundary':return None
    if state['active_native_jobs']:raise ValueError('native job still marked active at stop boundary')
    if not (active/'STOP_AFTER_SEGMENT').exists():raise ValueError('missing explicit segment stop request')
    checkpoint=Path(state['latest_checkpoint']).resolve()
    if not checkpoint.is_relative_to(active.resolve()):raise ValueError('checkpoint is outside stopped run')
    segment=checkpoint.parent;report_bytes=(segment/'report.json').read_bytes();report=json.loads(report_bytes)
    audit_path=segment/'vector_ppo_audit.json';audit=json.loads(audit_path.read_text())
    execution=json.loads((segment/'execution.json').read_text())
    if not report['passed'] or not audit['passed'] or audit['report_sha256']!=hashlib.sha256(report_bytes).hexdigest():
        raise ValueError('completed segment audit missing, failed or stale')
    if execution['exit_code']!=0 or not execution['native_shutdown_returned']:raise ValueError('native exit was not clean')
    import torch
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    steps=saved['train_steps']
    if (steps!=state['saved_total_steps'] or steps!=state['initial_train_steps']+state['independently_audited_steps'] or
            steps!=report['initial_train_steps']+audit['total_samples']):raise ValueError('saved/audited total steps disagree')
    if checkpoint.name!=f"checkpoint_{len(report['updates'])}.pt":raise ValueError('checkpoint is not final audited update')
    if saved.get('native_vector_state',{}).get('version')!='native_vector_learner_v1':raise ValueError('complete learner/RNG state required')
    if saved['native_vector_state'].get('contract',{}).get('diagnostic_fault_injection') is not None:
        raise ValueError('diagnostic checkpoint cannot enter production')
    if steps>=target or steps%768:raise ValueError('target must exceed a complete saved update')
    return dict(passed=True,saved_train_steps=steps,checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_full_audit=str(audit_path),source_full_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        scope='Completed segment with clean native exit and full independent audit; learner resumes into fresh episodes')


def run(args):
    out=args.output.resolve();active=args.active.resolve();target=args.total_steps
    if target<=0 or target%768:raise ValueError('target must be an exact positive PPO update boundary')
    if not (active/'STOP_AFTER_SEGMENT').exists():raise ValueError('request segment stop before launching queue')
    if args.next_output.exists():raise ValueError('continuation output already exists')
    source=Path(json.loads((active/'status.json').read_text())['source_root'])
    manifest=json.loads((active/'frozen_sources.json').read_text())
    def verify_sources():
        if not all(hashlib.sha256((source/name).read_bytes()).hexdigest()==sha for name,sha in manifest.items()):
            raise ValueError('validated training sources changed')
    verify_sources();out.mkdir(parents=True,exist_ok=True)
    lock=out/'queue.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    state=dict(stage='waiting_for_saved_segment',planned_total_steps=target,queue_pid=os.getpid(),
        active_run=str(active),continuation_output=str(args.next_output.resolve()),source_root=str(source),
        includes_previous_steps=True,training_complete=False)
    child=None
    try:
        while True:
            previous=json.loads((active/'status.json').read_text())
            state.update(saved_total_steps=previous['saved_total_steps'],active_native_jobs=previous['active_native_jobs'])
            write_json(out/'status.json',state)
            if (out/'CANCEL').exists():
                state.update(stage='queue_cancelled_before_continuation');return
            review=completed_boundary(active,target)
            if review is not None and not process_running(previous['driver_pid']) and not process_running(previous.get('native_pid',0)):
                break
            time.sleep(5)
        verify_sources()
        review_path=out/'resume_review.json';write_json(review_path,review)
        command=[sys.executable,'-u',str(source/'training/scripts/run_vector_long_training.py'),
            '--pilot',str(args.pilot.resolve()),'--resume-from',review['checkpoint'],
            '--resume-review',str(review_path),'--total-steps',str(target),'--output',str(args.next_output.resolve())]
        write_json(out/'continuation_command.json',command)
        # This freezes the exact previous validated source again; live edits
        # made while waiting cannot silently change the overnight experiment.
        with (out/'continuation_driver.log').open('w') as log:
            child=subprocess.Popen(command,cwd=source,stdout=log,stderr=subprocess.STDOUT)
            state.update(stage='continuation_starting',driver_pid=child.pid,active_run=str(args.next_output.resolve()))
            while child.poll() is None:
                progress=args.next_output/'status.json'
                if progress.exists():
                    current=json.loads(progress.read_text())
                    for key in ('stage','saved_total_steps','active_native_jobs','latest_checkpoint','native_pid','independently_audited_steps'):
                        if key in current:state[key]=current[key]
                write_json(out/'status.json',state);time.sleep(5)
        if child.returncode:raise RuntimeError('continuation stopped with error; evidence preserved, no automatic retry')
        final=json.loads((args.next_output/'status.json').read_text())
        state.update(saved_total_steps=final['saved_total_steps'],active_native_jobs=False,latest_checkpoint=final.get('latest_checkpoint'))
        complete=final['stage']=='training_budget_complete_evaluation_pending' and final['saved_total_steps']==target
        state.update(stage=final['stage'],training_complete=complete)
    except BaseException:
        state.update(stage='failed_requires_review',exception=traceback.format_exc())
        if child is not None and child.poll() is None:
            # Do not leave its next segment scheduled after queue interruption.
            (args.next_output/'STOP_AFTER_SEGMENT').write_text('Supervising queue interrupted; stop at saved segment.\n')
        raise
    finally:
        write_json(out/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('active','output','next-output','pilot'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--total-steps',type=int,required=True)
    run(p.parse_args())
