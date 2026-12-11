#!/usr/bin/env python3
"""Segmented single-Kit PPO, with learner resume and native audits.

New v5 run only; does not resume the previously stopped depth10 training.
Each segment starts fresh physics/maps and restores only learner/Adam/RNG.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def budget_segments(requested_total_steps,initial_steps=0):
    """Round the total target up to full 768-sample PPO updates."""
    if requested_total_steps<=0 or initial_steps<0 or initial_steps%768:
        raise ValueError('positive target and an initial checkpoint on a 768-step boundary required')
    target=((requested_total_steps+767)//768)*768
    if initial_steps>=target:raise ValueError('checkpoint has already reached the requested budget')
    updates=(target-initial_steps)//768
    return target,[min(4,updates-i) for i in range(0,updates,4)]


def write_json(path,data):
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def save_curve(directory,plot_python,script):
    # Isaac's Python has no matplotlib. Do not inject its libraries into the
    # separate plotting interpreter or mutate the simulation environment.
    env=os.environ.copy()
    for name in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):
        env.pop(name,None)
    env['MPLCONFIGDIR']=str(directory/'matplotlib_cache')
    with (directory/'plot.log').open('a') as log:
        subprocess.run([str(plot_python),str(script),str(directory)],env=env,
            stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)



def validate_pilot(pilot):
    validation=json.loads((pilot/'vector_ppo_audit.json').read_text())
    report_bytes=(pilot/'report.json').read_bytes();runtime=json.loads(report_bytes)
    if validation.get('report_sha256')!=hashlib.sha256(report_bytes).hexdigest():raise ValueError('pilot audit does not match its report')
    if not validation['passed'] or not validation['timeout_successor_tensor_replay']:raise ValueError('full-episode native audit must pass first')
    if (runtime.get('schema')!='single_kit_candidate_ppo_pilot_v3' or not runtime['passed'] or
            runtime['task_config']['candidate_ppo']['episode_steps']<120 or runtime['metrics']['samples']<512):
        raise ValueError('120-second/512-sample prerequisite missing')
    return validation,runtime


def validate_resume_review(checkpoint,review_path,steps):
    if review_path is None:raise ValueError('resume requires the saved-prefix review')
    review=json.loads(review_path.read_text())
    if (not review.get('passed') or review.get('saved_train_steps')!=steps or
            review.get('checkpoint_sha256')!=hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
        raise ValueError('resume review does not match checkpoint and completed steps')
    return review


def estimate_disk_budget(pilot,new_steps):
    """Scale evidence storage to this budget, using an audited run and headroom."""
    if new_steps<=0:raise ValueError('positive new sample budget required')
    report=json.loads((pilot/'report.json').read_text());samples=report['metrics']['samples']
    if samples<=0:raise ValueError('pilot has no samples')
    measured=sum(p.stat().st_size for p in pilot.rglob('*') if p.is_file() and not p.is_symlink())
    per_sample=max(measured/samples,1024**2)
    reserve=15*1024**3
    return dict(pilot_bytes=measured,pilot_samples=samples,bytes_per_sample_floor=per_sample,
        safety_factor=2.,reserve_bytes=reserve,required_free_bytes=int(2*per_sample*new_steps+reserve+512*1024**2))


def run(args):
    previous=args.resume_from.resolve() if args.resume_from else None
    initial_steps=0
    if previous is not None:
        import torch
        checkpoint=torch.load(previous,map_location='cpu',weights_only=True)
        if checkpoint.get('native_vector_state',{}).get('version')!='native_vector_learner_v1':
            raise ValueError('native learner/Adam/RNG checkpoint required')
        initial_steps=int(checkpoint['train_steps'])
        validate_resume_review(previous,args.resume_review,initial_steps)
    target,segment_updates=budget_segments(args.total_steps,initial_steps)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    pilot=args.pilot.resolve();validation,runtime=validate_pilot(pilot)
    subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
    if runtime['num_envs']!=args.num_envs:raise ValueError('pilot must validate the selected world count')
    storage=estimate_disk_budget(pilot,target-initial_steps)
    if shutil.disk_usage(output).free<storage['required_free_bytes']:raise RuntimeError('insufficient disk for measured evidence budget and reserve')
    frozen=output/'frozen/training'
    for rel in ('training/racer_rmappo','training/scripts','configs'):
        shutil.copytree(ROOT/rel,frozen/rel,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (frozen/'third_party').symlink_to(ROOT/'third_party',target_is_directory=True)
    protocol=dict(schema='native_vector_long_v2',requested_total_steps=args.total_steps,total_steps=target,
        initial_train_steps=initial_steps,total_new_steps=target-initial_steps,worlds=args.num_envs,rollout_per_world=768//args.num_envs,
        samples_per_update=768,updates_per_segment=segment_updates,segments=len(segment_updates),episode_seconds=120,
        reset_mode='joint_on_any_episode_end',initialization=str(previous) if previous else 'fresh v5 policy, seed 7',
        control_barrier_protocol='joint_control_boundary_v1',
        planning_rejection='terminal with original penalty; peers truncated at same control tick; actual-duration discount',
        resume='learner, Adam, CPU/Python/NumPy RNG; fresh physics and maps each segment',
        optimizer_epochs=4,minibatch_size=128,plot_python=str(args.plot_python),
        flight_bound_protocol='tracking_tube_v2',
        evidence='Raw depth and maps, per-control physical traces, actions/masks/reward terms, per-update learner stats and atomic checkpoints; CSV/PNG/SVG summaries',
        independent_worlds_not_swarm=True,old_depth10_run_resumed=False,teacher_enabled=False,
        resume_review=str(args.resume_review.resolve()) if args.resume_review else None,
        history_parent_checkpoint=str(args.history_parent_checkpoint.resolve()) if args.history_parent_checkpoint else str(previous),
        disk_budget=storage,pilot=str(pilot),pilot_audit_sha256=hashlib.sha256((pilot/'vector_ppo_audit.json').read_bytes()).hexdigest())
    write_json(output/'protocol.json',protocol)
    files=[*sorted((frozen/'training/racer_rmappo').glob('*.py')),*sorted((frozen/'training/scripts').glob('*.py')),*sorted((frozen/'configs').glob('*.yaml'))]
    write_json(output/'frozen_sources.json',{str(p.relative_to(frozen)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    status=dict(stage='starting',planned_total_steps=target,initial_train_steps=initial_steps,
        planned_new_steps=target-initial_steps,saved_new_steps=0,saved_total_steps=initial_steps,independently_audited_steps=0,
        active_native_jobs=False,driver_pid=os.getpid(),source_root=str(frozen),learning_improvement_proven=False)
    write_json(output/'status.json',status);progress=[]
    try:
        for segment,updates in enumerate(segment_updates):
            if (output/'STOP_AFTER_SEGMENT').exists():
                status.update(stage='stopped_at_saved_segment_boundary');break
            if shutil.disk_usage(output).free<storage['reserve_bytes']:raise RuntimeError('disk reserve reached before starting another segment')
            directory=output/f'segment_{segment:03d}';log_path=output/f'segment_{segment:03d}.log'
            command=[sys.executable,'-u',str(frozen/'training/scripts/train_vector_candidate_pilot.py'),
                '--config',str(frozen/'configs/exploration_v5_task_completion_isaac.yaml'),
                '--task-config',str(frozen/'configs/exploration_v5_task_completion.yaml'),
                '--num-envs',str(args.num_envs),'--steps',str(768//args.num_envs),'--updates',str(updates),'--episode-steps','120','--output',str(directory)]
            if previous is not None:command+=['--resume',str(previous)]
            write_json(output/f'command_{segment:03d}.json',command)
            with log_path.open('w') as log:
                process=subprocess.Popen(command,cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
                status.update(stage='training',segment=segment,active_native_jobs=True,native_pid=process.pid,current_output=str(directory))
                write_json(output/'status.json',status);observed_updates=0
                def publish_progress():
                    nonlocal observed_updates
                    evidence=directory/'training_progress.jsonl'
                    if evidence.exists():
                        rows=[json.loads(x) for x in evidence.read_text().splitlines(keepends=True) if x.endswith('\n') and x.strip()]
                        if len(rows)>observed_updates:
                            progress.extend(rows[observed_updates:]);observed_updates=len(rows)
                            status['saved_total_steps']=rows[-1]['initial_train_steps']+rows[-1]['completed_samples']
                            status['saved_new_steps']=status['saved_total_steps']-initial_steps
                            status['latest_checkpoint']=str(directory/f'checkpoint_{observed_updates}.pt')
                            write_json(output/'status.json',status);write_json(output/'progress.json',progress)
                            try:save_curve(output,args.plot_python,frozen/'training/scripts/plot_vector_learning.py')
                            except Exception:write_json(output/'plot_error.json',dict(error=traceback.format_exc()))
                while process.poll() is None:
                    time.sleep(5)
                    publish_progress()
                publish_progress()
                code=process.returncode
            execution=dict(exit_code=code,native_shutdown_returned='ISAAC_NATIVE_SHUTDOWN_RETURNED' in log_path.read_text(errors='replace'))
            if directory.exists():write_json(directory/'execution.json',execution)
            status['active_native_jobs']=False;status['stage']='auditing';write_json(output/'status.json',status)
            try:save_curve(output,args.plot_python,frozen/'training/scripts/plot_vector_training_details.py')
            except Exception:write_json(output/'detail_plot_error.json',dict(error=traceback.format_exc()))
            if code!=0 or not execution['native_shutdown_returned']:raise RuntimeError(f'native segment {segment} failed; preserve evidence and review before continuing')
            with (output/f'audit_{segment:03d}.log').open('w') as log:
                audited=subprocess.run([sys.executable,str(frozen/'training/scripts/audit_vector_candidate_ppo.py'),str(directory),'--source-root',str(frozen)],cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
            if audited.returncode:raise RuntimeError(f'independent audit of segment {segment} failed')
            previous=directory/f'checkpoint_{updates}.pt'
            completed=sum(segment_updates[:segment+1])*768
            status.update(independently_audited_steps=completed,saved_new_steps=completed,
                saved_total_steps=initial_steps+completed,latest_checkpoint=str(previous))
            write_json(output/'status.json',status)
        else:status['stage']='training_budget_complete_evaluation_pending'
        status['active_native_jobs']=False;write_json(output/'status.json',status)
    except BaseException:
        status.update(stage='failed_requires_review',exception=traceback.format_exc())
        write_json(output/'status.json',status);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plot-python',type=Path,default=Path('/home/lww4090/anaconda3/bin/python3'))
    parser.add_argument('--total-steps',type=int,default=35000,help='Total learner steps including a resumed checkpoint; rounded up to a full 768-step update')
    parser.add_argument('--resume-from',type=Path,help='Native vector checkpoint; restores learner/Adam/RNG into fresh episodes')
    parser.add_argument('--resume-review',type=Path,help='Passed saved-prefix review for the initial resumed checkpoint')
    parser.add_argument('--num-envs',type=int,choices=(4,8),default=4)
    parser.add_argument('--history-parent-checkpoint',type=Path,help='Original lineage checkpoint when collector width was explicitly resized')
    run(parser.parse_args())
