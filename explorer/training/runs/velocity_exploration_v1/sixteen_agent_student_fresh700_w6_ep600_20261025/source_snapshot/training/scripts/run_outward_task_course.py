#!/usr/bin/env python3
"""Frozen, bounded Isaac comparison: coarse task alone vs coarse task + potential.

Four independent single-drone worlds, never a claim of multi-drone training.
Two 15360-transition segments per arm. No restart/overwrite after a failed stage.
"""
import argparse,concurrent.futures,copy,csv,hashlib,json,os,shutil,signal,subprocess,sys,threading,time,traceback
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2]
PLOT_PYTHON=Path('/home/lww4090/anaconda3/envs/NavRL/bin/python')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def prepare(output,checkpoint):
    import torch
    checkpoint_metadata=torch.load(checkpoint,map_location="cpu",weights_only=True)
    source_steps=int(checkpoint_metadata["train_steps"])
    if source_steps<0:raise ValueError("invalid source training step count")
    if shutil.disk_usage(output.parent).free/2**30<125:raise RuntimeError('need 125 GiB free for the bounded course plus reserve')
    a=yaml.safe_load((ROOT/'configs/exploration_v3_c1b_outward_task.yaml').read_text())
    b=yaml.safe_load((ROOT/'configs/exploration_v3_c1b_outward_potential.yaml').read_text())
    common=copy.deepcopy(b);potential=common.pop('task_potential');assert a==common
    output.mkdir(parents=True,exist_ok=False)
    frozen=output/'frozen/training';(frozen/'training').mkdir(parents=True)
    for name in ('racer_rmappo','scripts'):
        shutil.copytree(ROOT/'training'/name,frozen/'training'/name,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',frozen/'configs')
    (frozen/'third_party').symlink_to((ROOT/'third_party').resolve(),target_is_directory=True)
    shutil.copy2(checkpoint,output/'initial_weights.pt');shutil.copy2(Path(__file__),output/'driver.py')
    for arm,task in (('task',a),('potential',b)):
        for variant in ('greedy','categorical','shifted'):
            cfg=copy.deepcopy(task)
            cfg['comparison']['network_action_mode']='greedy' if variant=='greedy' else 'categorical'
            cfg['comparison']['action_sampling_seed']=29
            if variant=='shifted':cfg['scene_override']['spawn_position_m']=[.25,-.25,2.5]
            (frozen/f'configs/outward_{arm}_{variant}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    manifest={str(p.relative_to(frozen)):digest(p) for folder in ('training/racer_rmappo','training/scripts','configs')
        for p in sorted((frozen/folder).rglob('*')) if p.is_file()}
    write(output/'source_manifest.json',manifest)
    protocol=dict(schema='outward_fixed_task_ablation_v1',created_unix_s=time.time(),initial_checkpoint=str(checkpoint),
        initial_checkpoint_sha256=digest(checkpoint),driver_sha256=digest(output/'driver.py'),
        source_manifest_sha256=digest(output/'source_manifest.json'),source_checkpoint_steps=source_steps,
        source_learning_origin=checkpoint_metadata.get('learning_origin'),
        arms=['task','potential'],task_config=a,potential=potential,workers=4,rollout_per_worker=192,
        samples_per_update=768,new_steps_per_arm=30720,segments_per_arm=2,steps_per_segment=15360,
        updates_per_arm=40,full_360_step_episodes_per_arm=80,
        weights_only_transfer=True,optimizer_and_step_counter_reset=True,fresh_physics_per_segment=True,
        same_ppo_seed=7,rule_teacher_actions_executed=False,view_retry_enabled=False,
        minimum_free_disk_gib=20,minimum_available_ram_gib=12,max_simultaneous_native_worlds=4,
        pilot_steps=360,evaluation_steps=360,evaluation_seed=29,
        evaluation_at_new_steps=[15360,30720],final_heldout_spawn_m=[.25,-.25,2.5],
        primary_outcomes=['continuous actual east exit duration','completed new observation cells beyond x=3m',
            'last 120 steps new measured voxels','new observed safe connected cells','physical safety'],
        potential_reward_is_not_exploration_credit=True,ordinary_metric_fluctuation_stops_training=False,
        stop_conditions=['native safety failure','nonfinite update','integrity audit failure','resource reserve','stage timeout'],
        limitations=['one training layout and one seed; diagnostic ablation, not statistical significance',
            'fixed coarse task within episode, no dynamic region completion/support scheduler',
            'euclidean region distance is not obstacle-aware path length',
            'surviving one outward task does not demonstrate full-region or swarm exploration'])
    write(output/'protocol.json',protocol)
    print(json.dumps(dict(output=str(output),total_new_steps=61440,free_disk_gib=shutil.disk_usage(output).free/2**30),indent=2))


def execute(root):
    protocol=json.loads((root/'protocol.json').read_text());frozen=root/'frozen/training';scripts=frozen/'training/scripts'
    assert digest(root/'driver.py')==protocol['driver_sha256']
    assert digest(root/'source_manifest.json')==protocol['source_manifest_sha256']
    assert digest(root/'initial_weights.pt')==protocol['initial_checkpoint_sha256']
    assert all(digest(frozen/p)==h for p,h in json.loads((root/'source_manifest.json').read_text()).items())
    if (root/'driver_status.json').exists():raise RuntimeError('existing status: inspect it, do not silently rerun')
    lock=threading.RLock();stop=threading.Event();active={}
    state=dict(status='pilots',pid=os.getpid(),started_unix_s=time.time(),stages=[],training_steps_completed_by_arm=dict(task=0,potential=0))
    def save():
        with lock:write(root/'driver_status.json',state)
    def resources():
        mem={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
        disk=shutil.disk_usage(root).free/2**30;ram=mem['MemAvailable']/2**20
        if disk<protocol['minimum_free_disk_gib'] or ram<protocol['minimum_available_ram_gib']:
            raise RuntimeError(f'resource reserve reached: disk {disk:.2f} GiB, RAM {ram:.2f} GiB')
        return dict(free_disk_gib=disk,available_ram_gib=ram)
    def terminate(process):
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait(timeout=10)
    def cleanup():
        stop.set()
        with lock:processes=list(active.values())
        for process in processes:terminate(process)
    def command(name,args,timeout=3600):
        if stop.is_set():raise RuntimeError('course stopped')
        resource=resources()
        with (root/(name+'.log')).open('w') as stream:
            with lock:
                if stop.is_set():raise RuntimeError('course stopped')
                process=subprocess.Popen([str(x) for x in args],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                active[process.pid]=process
                row=dict(name=name,status='running',pid=process.pid,command=[str(x) for x in args],started_unix_s=time.time(),resources_at_start=resource)
                state['stages'].append(row);save()
            print('START',name,process.pid,flush=True);started=time.monotonic()
            try:
                while process.poll() is None:
                    if stop.is_set():raise RuntimeError('another stage stopped the course')
                    if time.monotonic()-started>timeout:raise TimeoutError(name)
                    resource=resources()
                    with lock:state['resources']=resource;state['heartbeat_unix_s']=time.time();save()
                    time.sleep(10)
                if process.returncode:raise RuntimeError(f'{name} exited {process.returncode}')
                with lock:row.update(status='complete',exit_code=process.returncode,wall_s=time.monotonic()-started);save()
                print('EXIT',name,process.returncode,flush=True)
            except BaseException as exc:
                stop.set();terminate(process)
                with lock:row.update(status='failed',exit_code=process.returncode,error=repr(exc),wall_s=time.monotonic()-started);save()
                raise
            finally:
                with lock:active.pop(process.pid,None)
    def evaluate(name,arm,variant,checkpoint):
        config=frozen/f'configs/outward_{arm}_{variant}.yaml';directory=root/name
        args=[sys.executable,'-u',scripts/'diagnose_isaac_native_planner.py','--headless','--case','candidate_compare',
            '--comparison-policy','rule' if checkpoint is None else 'ppo','--task-config',config,'--record-depth','--output',directory]
        if checkpoint is not None:args+=['--checkpoint',checkpoint]
        command(name,args)
        args=[sys.executable,scripts/'audit_candidate_evaluation.py',directory,'--source-root',frozen]
        if checkpoint is not None:args+=['--checkpoint',checkpoint]
        command(name+'_audit',args)
    save()
    try:
        # Both are feasibility/integrity pilots, not trained-performance claims.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(evaluate,'pilot_ppo','potential','categorical',root/'initial_weights.pt'),
                     pool.submit(evaluate,'pilot_rule','potential','greedy',None)]
            for future in concurrent.futures.as_completed(futures):future.result()
        with lock:state['status']='training';save()
        runs={arm:[] for arm in protocol['arms']}
        for target in protocol['evaluation_at_new_steps']:
            for arm in protocol['arms']:
                name=f'{arm}_train_to_{target:05d}';directory=root/name
                previous=runs[arm][-1]/'candidate_policy.pt' if runs[arm] else root/'initial_weights.pt'
                args=[sys.executable,'-u',scripts/'train_candidate_parallel.py','--task-config',frozen/f'configs/exploration_v3_c1b_outward_{arm}.yaml',
                    '--workers','4','--rollout-per-worker','192','--steps','15360','--record-depth','--output',directory,
                    '--resume' if runs[arm] else '--init-weights',previous]
                command(name,args,timeout=36000)
                command(name+'_audit',[sys.executable,scripts/'audit_parallel_candidate_run.py',directory,'--sensor-audits'],timeout=7200)
                if runs[arm]:command(name+'_resume_audit',[sys.executable,scripts/'audit_resume_boundary.py',directory])
                runs[arm].append(directory)
                with lock:state['training_steps_completed_by_arm'][arm]=target;save()
                command(name+'_summary',[sys.executable,scripts/'summarize_completed_training.py',*runs[arm],'--output',root/f'{arm}_summary_{target:05d}'],timeout=3600)
                command(name+'_curves',[PLOT_PYTHON,scripts/'plot_parallel_training_progress.py',*runs[arm],'--output',root/f'{arm}_curves_{target:05d}'])
                for variant in (['greedy','categorical'] if target==15360 else ['greedy','categorical','shifted']):
                    evaluate(f'{arm}_{target:05d}_{variant}',arm,variant,directory/'candidate_policy.pt')
        # Compare physical exploration measures, with shaping separated from return.
        rows=[]
        for directory in sorted(root.iterdir()):
            gate=directory/'evaluation_gate.json'
            if not gate.is_file():continue
            g=json.loads(gate.read_text());r=json.loads((directory/'report.json').read_text())
            potential=sum(t['reward_components'].get('task_potential',0.) for t in r['transitions'])
            rows.append(dict(name=directory.name,audit_passed=g['passed'],outward_gate_passed=g['outward_gate_passed'],
                task_potential_return=potential,unshaped_return=sum(t['reward'] for t in r['transitions'])-potential,
                summary=g['summary'],outward_criteria=g['outward_criteria']))
        write(root/'comparison.json',dict(evaluations=rows,protocol_sha256=digest(root/'protocol.json'),
            scope='One-seed controlled ablation; heldout shift is not a new layout; no swarm claim.'))
        with lock:state.update(status='complete',completed_unix_s=time.time());save()
    except BaseException as exc:
        cleanup()
        with lock:state.update(status='failed',error=repr(exc),traceback=traceback.format_exc());save()
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--output',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare and a.output and a.checkpoint and not a.run:prepare(a.output.resolve(),a.checkpoint.resolve())
    elif a.run and not a.prepare and not a.output and not a.checkpoint:execute(a.run.resolve())
    else:p.error('use --prepare --output NEW_ROOT --checkpoint POLICY or --run ROOT')
