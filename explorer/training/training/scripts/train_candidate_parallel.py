#!/usr/bin/env python3
"""Synchronous shared PPO with isolated, real Isaac collector processes.

No ROS, synthetic transitions, cross-worker GAE, or asynchronous policy lag.
A sequential collection mode supplies the same two-world throughput control.
"""
from pathlib import Path
import argparse,copy,hashlib,json,math,os,shutil,socket,subprocess,sys,tempfile,time,traceback
from multiprocessing.connection import Listener
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))


def json_write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def freeze_and_reexec(args):
    args.output.mkdir(parents=True,exist_ok=False)
    frozen=args.output/'frozen/training';frozen.mkdir(parents=True)
    shutil.copytree(ROOT/'training/racer_rmappo',frozen/'training/racer_rmappo',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'training/scripts',frozen/'training/scripts',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',frozen/'configs')
    (frozen/'third_party').symlink_to((ROOT/'third_party').resolve(),target_is_directory=True)
    for key in ('config','task_config','vehicle_config'):
        source=getattr(args,key);target=frozen/'configs'/('parallel_input_'+key+'.yaml')
        shutil.copyfile(source,target);setattr(args,key,target)
    json_write(args.output/'frozen_sources.json',{str(p.relative_to(frozen)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [* (frozen/'training/racer_rmappo').glob('*.py'),* (frozen/'training/scripts').glob('*.py'),* (frozen/'configs').glob('*.yaml')]})
    for key,name in (('resume','resume_policy.pt'),('init_weights','weights_init_policy.pt')):
        if getattr(args,key) is not None:
            target=args.output/name;shutil.copy2(getattr(args,key),target);setattr(args,key,target)
    command=[sys.executable,str(frozen/'training/scripts'/Path(__file__).name),'--frozen','--output',str(args.output),
        '--config',str(args.config),'--task-config',str(args.task_config),'--vehicle-config',str(args.vehicle_config),
        '--workers',str(args.workers),'--steps',str(args.steps),'--rollout-per-worker',str(args.rollout_per_worker),
        '--mode',args.mode,'--startup-timeout',str(args.startup_timeout)]
    if args.record_depth:command.append('--record-depth')
    if args.resume is not None:command.extend(['--resume',str(args.resume)])
    if args.init_weights is not None:command.extend(['--init-weights',str(args.init_weights)])
    os.execv(sys.executable,command)


def observation(value):
    if value is None:return None
    batch=SimpleNamespace(batch_id=value['batch_id'],episode_id=value['episode_id'])
    if 'candidate_ids' in value:
        batch.slots=[SimpleNamespace(candidate_id=c) if c else None for c in value['candidate_ids']]
    return SimpleNamespace(tensors=value['tensors'],batch=batch)


def receive(connection,process,timeout=240.):
    deadline=time.monotonic()+timeout
    while not connection.poll(.2):
        if process.poll() is not None:raise RuntimeError(f'collector exited {process.returncode}')
        if time.monotonic()>deadline:raise TimeoutError('collector response timeout')
    return connection.recv()


def restore_learner(path,settings,task,interface):
    """Restore learning state; simulator/map state always starts fresh episodes."""
    import torch
    from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest,candidate_components
    _,model_class=candidate_components(task)
    model,meta=load_checkpoint(path,settings['device'],expected_schema=model_class().policy_schema)
    if meta['region_config']!=task.get('region_tasks'):raise ValueError('resume task assignments differ')
    previous=meta['training_config']
    if {k:v for k,v in previous.items() if k!='total_steps'}!={k:v for k,v in settings.items() if k!='total_steps'}:
        raise ValueError('resume PPO settings differ beyond additional step budget')
    old=meta.get('interface_config') or {};changes={}
    for key in old.keys()|interface.keys():
        value=interface.get(key)
        if key=='parallel_collection':continue
        if key=='planning':
            before=old.get(key,{})
            for field in before.keys()|value.keys():
                if before.get(field)!=value.get(field):changes[field]=dict(before=before.get(field),after=value.get(field))
            if set(changes)-{'braking_acceleration_fraction','retain_certified_hold_on_plan_rejection','enforce_actual_dynamics','certified_wait_stop_max_s'}:
                raise ValueError('resume planning interface changed beyond explicit execution safeguards')
        elif old.get(key)!=value:raise ValueError('resume interface changed: '+key)
    state=meta.get('parallel_state',{})
    if 'torch_rng_state' not in state:raise ValueError('parallel checkpoint with saved Torch RNG required')
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate']);optimizer.load_state_dict(meta['optimizer'])
    torch.set_rng_state(state['torch_rng_state'].cpu())
    details=dict(checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        initial_train_steps=int(meta['train_steps']),initial_parameter_sha256=parameter_digest(model),
        optimizer_restored=True,torch_rng_restored=True,execution_changes=changes,
        simulator_state_restored=False,fresh_episodes_required=True,
        source_physical_safety_not_certified_by_checkpoint=True,learning_origin=meta.get('learning_origin'))
    return model,optimizer,details


def initialize_weights(path,settings,task,interface):
    """Explicit transfer: import compatible weights, keep fresh optimizer/seed/counter.

    Changed sensing/tasks are recorded, never disguised as exact continuation.
    Loading a model consumes initialization randomness; preserve the new run RNG.
    """
    import torch
    from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest,candidate_components
    with torch.random.fork_rng(devices=[]):
        _,model_class=candidate_components(task)
        expected=model_class()
        model,meta=load_checkpoint(path,settings['device'],expected_schema=expected.policy_schema)
    if model.model_config!=expected.model_config:
        raise ValueError('weight transfer model architecture differs')
    if meta.get('action_semantics')!='64 frozen pose slots, CONTINUE, WAIT; batch_id required' or task['planning']['slots']!=64:
        raise ValueError('weight transfer action contract differs')
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('weight transfer contains nonfinite parameters')
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    previous=meta.get('interface_config') or {}
    changes={key:dict(before=previous.get(key),after=interface.get(key))
        for key in previous.keys()|interface.keys()
        if key!='parallel_collection' and previous.get(key)!=interface.get(key)}
    details=dict(kind='weights_only_transfer_v1',checkpoint=str(path),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_train_steps=int(meta['train_steps']),initial_train_steps=0,
        initial_parameter_sha256=parameter_digest(model),optimizer_restored=False,
        torch_rng_restored=False,new_run_rng_preserved=True,simulator_state_restored=False,
        fresh_episodes_required=True,interface_changes=changes,
        source_training_config=meta['training_config'],source_region_config=meta.get('region_config'),
        source_learning_origin=meta.get('learning_origin'),
        source_physical_safety_not_certified_by_checkpoint=True)
    return model,optimizer,details


def train(args):
    import numpy as np
    import torch
    import yaml
    from racer_rmappo.candidate_ppo import candidate_components,save_checkpoint,load_checkpoint,update_ppo,parameter_digest
    from racer_rmappo.candidate_policy import stack_observations,elapsed_gae
    from racer_rmappo.rule_guidance import guidance_coefficient,teacher_targets
    task=yaml.safe_load(args.task_config.read_text());cfg=yaml.safe_load(args.config.read_text())
    settings=copy.deepcopy(task['candidate_ppo']);settings['total_steps']=args.steps
    settings['rollout_steps']=args.workers*args.rollout_per_worker
    guided=settings.get('rule_guidance') is not None
    guidance_coefficient(settings,0)  # Validate before launching native collectors.
    task['candidate_ppo']=settings  # Preserve the actual CLI budget in all worker reports.
    if args.steps%(args.workers*args.rollout_per_worker):raise ValueError('complete synchronized rollout batches required')
    torch.set_num_threads(2);torch.manual_seed(settings['seed']);np.random.seed(settings['seed'])
    _,model_class=candidate_components(task);model=model_class().to(settings['device'])
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    collection=dict(workers=args.workers,mode=args.mode,rollout_per_worker=args.rollout_per_worker,
        total_steps=args.steps,steps_per_worker=args.steps//args.workers,shared_policy=True,
        independent_worlds=True,swarm_training=False,time_major_gae=True,record_depth=args.record_depth)
    interface=dict(camera=cfg['camera'],planning=task['planning'],execution=task['execution'],
        candidate_proposal=task['mission'].get('active_observation'),execution_feedback=task.get('execution_feedback'),
        view_retry=task.get('view_retry'),exploration_reward=task.get('exploration_reward'),parallel_collection=collection)
    if task.get('map',{}).get('classification') is not None:
        interface['map_classification']=task['map']['classification']
    if task.get('task_potential') is not None:interface['task_potential']=task['task_potential']
    if task.get('task_navigation') is not None:interface['task_navigation']=task['task_navigation']
    if task.get('task_completion') is not None:interface['task_completion']=task['task_completion']
    initial_steps=0;resume=None;weights_initialization=None;learning_origin=None
    if args.resume is not None:
        model,optimizer,resume=restore_learner(args.resume,settings,task,interface);initial_steps=resume['initial_train_steps']
        learning_origin=resume.get('learning_origin')
    elif args.init_weights is not None:
        model,optimizer,weights_initialization=initialize_weights(args.init_weights,settings,task,interface)
        learning_origin=weights_initialization
    report=dict(initial_train_steps=initial_steps,resume=resume,weights_initialization=weights_initialization,learning_origin=learning_origin,schema='parallel_candidate_ppo_v1',status='starting',passed=False,collection=collection,
        task_config=task,config=cfg,settings=settings,initial_model_sha256=parameter_digest(model),
        updates=[],worker_results=[],performance={},training_success_proven=False)
    json_write(args.output/'run_status.json',report)
    (args.output/'checkpoints').mkdir();(args.output/'rollouts').mkdir()
    def checkpoint(version,steps):
        path=args.output/'checkpoints'/f'policy_{version:05d}.pt';tmp=path.with_suffix('.tmp')
        save_checkpoint(tmp,model,optimizer,settings,initial_steps+steps,task.get('region_tasks'),interface)
        payload=torch.load(tmp,map_location='cpu',weights_only=True)
        payload['learning_origin']=learning_origin
        payload['parallel_state']=dict(policy_version=version,steps_per_worker=steps//args.workers,
            torch_rng_state=torch.get_rng_state(),restart_requires_fresh_episodes=True)
        torch.save(payload,tmp);tmp.replace(path)
        return path
    first=checkpoint(0,0);shutil.copyfile(first,args.output/'initial_policy.pt')
    processes=[];connections=[];listeners=[];streams=[];observers=[];needs_reset=[]
    worker_configs=[];started=time.perf_counter();timing=dict(collection_wall_s=0.,inference_wall_s=0.,update_wall_s=0.,storage_wall_s=0.)
    completed=0;version=0;totals=dict(pose_selections=0,target_choice_opportunities=0,forced_wait_steps=0,wait_steps=0,completed_goals=0,new_sensor_voxels=0,first_connected_cells=0)
    def launch_worker(i,socket_dir):
        worker_task=copy.deepcopy(task);worker_task['parallel_collection']=dict(collection,worker_id=i)
        cycle=worker_task['region_tasks']['training_region_cycle'];offset=i%len(cycle)
        worker_task['region_tasks']['training_region_cycle']=cycle[offset:]+cycle[:offset]
        worker_path=ROOT/'configs'/f'parallel_worker_{i}.yaml';worker_path.write_text(yaml.safe_dump(worker_task,sort_keys=False));worker_configs.append(worker_path)
        address=Path(socket_dir)/f'worker_{i}.sock';listener=Listener(str(address),family='AF_UNIX')
        listener._listener._socket.settimeout(1.)
        listeners.append(listener);stream=(args.output/f'worker_{i}.log').open('w');streams.append(stream)
        command=[sys.executable,'-u',str(ROOT/'training/scripts/diagnose_isaac_native_planner.py'),'--case','candidate_collector',
            '--headless','--config',str(args.config),'--task-config',str(worker_path),'--vehicle-config',str(args.vehicle_config),
            '--collector-socket',str(address),'--worker-id',str(i),'--output',str(args.output/f'worker_{i}')]
        if args.record_depth:command.append('--record-depth')
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
        processes.append(process)
        print(f'COLLECTOR_START worker={i} pid={process.pid}',flush=True)
    def stop_workers():
        for connection in connections:
            try:connection.send(dict(kind='STOP'))
            except (OSError,EOFError):pass
        for i,connection in enumerate(connections):
            try:report['worker_results'].append(receive(connection,processes[i],120.))
            except (OSError,EOFError,RuntimeError,TimeoutError) as error:report['worker_results'].append(dict(worker_id=i,error=str(error),passed=False))
        for i,process in enumerate(processes):
            try:code=process.wait(timeout=120.)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:code=process.wait(timeout=20.)
                except subprocess.TimeoutExpired:process.kill();code=process.wait()
            json_write(args.output/f'worker_{i}_exit.json',dict(exit_code=code,pid=process.pid))
    with tempfile.TemporaryDirectory(prefix='racer_collect_') as sockets:
        try:
            for i in range(args.workers):launch_worker(i,sockets)
            deadline=time.monotonic()+args.startup_timeout
            for i,listener in enumerate(listeners):
                while True:
                    if processes[i].poll() is not None:raise RuntimeError(f'worker {i} failed during startup')
                    if time.monotonic()>deadline:raise TimeoutError('Isaac startup deadline exceeded')
                    try:connection=listener.accept();break
                    except socket.timeout:continue
                connections.append(connection);message=receive(connection,processes[i])
                if message['kind']!='READY' or message['worker_id']!=i:raise ValueError('wrong collector connection')
                observers.append(observation(message['observation']));needs_reset.append(False)
            timing['startup_wall_s']=time.perf_counter()-started
            report['status']='training';json_write(args.output/'run_status.json',report)
            print('COLLECTORS_READY='+json.dumps(dict(startup_wall_s=timing['startup_wall_s'])),flush=True)
            with (args.output/'progress.jsonl').open('w') as progress:
                while completed<args.steps:
                    if shutil.disk_usage(args.output).free < 20*1024**3:
                        raise RuntimeError('stop before collecting: fewer than 20 GiB remain for trace/checkpoint finalization')
                    samples=[];collect_started=time.perf_counter();worker_offset=completed//args.workers
                    for local_step in range(args.rollout_per_worker):
                        for i,reset in enumerate(needs_reset):
                            if reset:connections[i].send(dict(kind='RESET'))
                        for i,reset in enumerate(needs_reset):
                            if reset:
                                observers[i]=observation(receive(connections[i],processes[i])['observation']);needs_reset[i]=False
                        tick=time.perf_counter()
                        with torch.no_grad():
                            distribution,values=model(stack_observations(observers,settings['device']))
                            actions=distribution.sample();logp=distribution.log_prob(actions)
                        timing['inference_wall_s']+=time.perf_counter()-tick
                        payloads=[dict(kind='STEP',sequence=worker_offset+local_step,policy_version=version,
                            action=int(actions[i]),batch_id=obs.batch.batch_id) for i,obs in enumerate(observers)]
                        responses=[]
                        if args.mode=='parallel':
                            for c,msg in zip(connections,payloads):c.send(msg)
                            responses=[receive(c,p) for c,p in zip(connections,processes)]
                        else:
                            for c,p,msg in zip(connections,processes,payloads):c.send(msg);responses.append(receive(c,p))
                        bootstrap=[observation(r['observation']) if r['observation'] is not None else o for r,o in zip(responses,observers)]
                        tick=time.perf_counter()
                        with torch.no_grad():next_values=model(stack_observations(bootstrap,settings['device']))[1]
                        timing['inference_wall_s']+=time.perf_counter()-tick
                        for i,(obs,r,nxt) in enumerate(zip(observers,responses,bootstrap)):
                            if (r['kind']!='STEP' or r['worker_id']!=i or r['policy_version']!=version
                                    or r['sequence']!=worker_offset+local_step or r['info']['batch_id']!=obs.batch.batch_id):
                                raise ValueError('collector reply identity mismatch')
                            sample=dict(observation=obs,bootstrap=nxt,action=int(actions[i]),logp=float(logp[i]),value=float(values[i]),
                                next_value=0. if r['terminated'] else float(next_values[i]),reward=r['reward'],terminated=r['terminated'],
                                truncated=r['truncated'],elapsed=r['info']['elapsed_s'],worker_id=i,policy_version=version,info=r['info'])
                            samples.append(sample);info=r['info'];mask=obs.tensors['action_mask']
                            totals['pose_selections']+=int(info['requested']=='POSE');totals['wait_steps']+=int(info['requested']=='WAIT')
                            totals['target_choice_opportunities']+=int(mask[:-2].sum()>1)
                            totals['forced_wait_steps']+=int(mask.sum()==1 and mask[-1])
                            totals['completed_goals']+=info['completed_goals'];totals['new_sensor_voxels']+=info['new_sensor_voxels']
                            totals['first_connected_cells']+=info.get('first_certified_cells_this_step',0)
                            needs_reset[i]=r['terminated'] or r['truncated'];observers[i]=nxt
                        if any(r['terminated'] for r in responses):raise RuntimeError('physical safety termination: inspect preserved collector report')
                        completed+=args.workers
                        if (local_step+1)%8==0:print(f'PARALLEL_COLLECT steps={completed}/{args.steps} version={version} choices={totals["pose_selections"]}',flush=True)
                    timing['collection_wall_s']+=time.perf_counter()-collect_started
                    tick=time.perf_counter();fields=['action','logp','value','next_value','reward','terminated','truncated','elapsed']
                    # Preserve the exact consumed batch before any optimization.
                    arrays={k:np.stack([s['observation'].tensors[k] for s in samples]) for k in samples[0]['observation'].tensors}
                    arrays.update({'bootstrap__'+k:np.stack([s['bootstrap'].tensors[k] for s in samples]) for k in samples[0]['bootstrap'].tensors})
                    arrays.update({k:np.array([s[k] for s in samples]) for k in fields+['worker_id','policy_version']})
                    arrays.update(batch_id=np.array([s['observation'].batch.batch_id for s in samples]),episode_id=np.array([s['observation'].batch.episode_id for s in samples]))
                    guidance_args={}
                    if guided:
                        targets=teacher_targets([s['observation'] for s in samples])
                        coefficient=guidance_coefficient(settings,initial_steps+completed-len(samples))
                        arrays.update(teacher_action=targets,guidance_coefficient=np.array(coefficient),
                            candidate_ids=np.asarray([[p.candidate_id if p is not None else '' for p in s['observation'].batch.slots] for s in samples]))
                        guidance_args=dict(guidance_actions=targets,guidance_coefficient=coefficient)
                    shape=(args.rollout_per_worker,args.workers)
                    gae_fields=[torch.as_tensor(arrays[k],dtype=torch.bool if k in ('terminated','truncated') else torch.float32).reshape(shape)
                        for k in ['reward','value','next_value','terminated','truncated','elapsed']]
                    adv,returns=elapsed_gae(*gae_fields,settings['gamma'],settings['gae_lambda'])
                    arrays.update(advantage=adv.numpy().ravel(),returns=returns.numpy().ravel(),trajectory_shape=np.array(shape))
                    np.savez_compressed(args.output/'rollouts'/f'update_{version:05d}.npz',**arrays)
                    timing['storage_wall_s']+=time.perf_counter()-tick
                    tick=time.perf_counter()
                    update=update_ppo(model,optimizer,[s['observation'] for s in samples],*[[s[k] for s in samples] for k in fields],settings,trajectory_shape=shape,**guidance_args)
                    timing['update_wall_s']+=time.perf_counter()-tick
                    version+=1;tick=time.perf_counter();saved=checkpoint(version,completed);timing['storage_wall_s']+=time.perf_counter()-tick
                    update.update(train_step=completed,cumulative_train_step=initial_steps+completed,policy_version=version,trajectory_shape=shape,parameter_sha256=parameter_digest(model))
                    report['updates'].append(update);report.update(completed_steps=completed,cumulative_train_steps=initial_steps+completed,policy_version=version,latest_checkpoint=str(saved),totals=dict(totals))
                    report['performance']=dict(timing,samples_per_collection_second=completed/timing['collection_wall_s'],wall_s=time.perf_counter()-started)
                    json_write(args.output/'run_status.json',report)
                    progress.write(json.dumps(dict(update=update,totals=totals,performance=report['performance']))+'\n');progress.flush()
                    print('PARALLEL_UPDATE='+json.dumps(dict(step=completed,updates=version,totals=totals,performance=report['performance'])),flush=True)
            shutil.copyfile(saved,args.output/'candidate_policy.pt')
            loaded,_=load_checkpoint(saved,settings['device'],expected_schema=model.policy_schema)
            report['checkpoint_reload_exact']=parameter_digest(loaded)==parameter_digest(model)
            stop_workers()
            report['passed']=(report['checkpoint_reload_exact'] and len(report['worker_results'])==args.workers and all(r.get('passed',False) for r in report['worker_results'])
                and all(p.returncode==0 for p in processes))
            report['status']='complete' if report['passed'] else 'failed'
        except BaseException:
            report['exception']=traceback.format_exc();report['status']='failed';traceback.print_exc()
            stop_workers()
        finally:
            for c in connections:c.close()
            for listener in listeners:listener.close()
            for stream in streams:stream.close()
            # Workers ran the immutable snapshot; archive exactly those bytes.
            for i in range(len(processes)):
                file=args.output/f'worker_{i}/report.json'
                if not file.exists():continue
                native=json.loads(file.read_text())
                for rel,digest in native['source_sha256'].items():
                    source=ROOT/rel
                    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise RuntimeError('frozen source mismatch')
                    dest=file.parent/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
            report['wall_s_including_start_stop']=time.perf_counter()-started
            json_write(args.output/'run_status.json',report);json_write(args.output/'summary.json',report)
    print('PARALLEL_RESULT='+json.dumps(dict(passed=report['passed'],status=report['status'],steps=completed)),flush=True)
    return 0 if report['passed'] else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/isaac_single.yaml')
    parser.add_argument('--task-config',type=Path,default=ROOT/'configs/exploration_v3_room_progress.yaml')
    parser.add_argument('--vehicle-config',type=Path,default=ROOT/'configs/exploration_v3_vehicle.yaml')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--steps',type=int,default=128);parser.add_argument('--rollout-per-worker',type=int,default=32)
    parser.add_argument('--mode',choices=('parallel','sequential'),default='parallel')
    parser.add_argument('--record-depth',action='store_true');parser.add_argument('--startup-timeout',type=float,default=360.)
    initialization=parser.add_mutually_exclusive_group()
    initialization.add_argument('--init-weights',type=Path,help='Explicit weights-only transfer to a new task/sensor contract; fresh Adam/RNG and step counter')
    initialization.add_argument('--resume',type=Path,help='Restore PPO/optimizer/RNG from a parallel checkpoint; --steps is the additional budget, with fresh simulation episodes')
    parser.add_argument('--frozen',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    for key in ('config','task_config','vehicle_config','output'):setattr(args,key,getattr(args,key).resolve())
    if not 1<=args.workers<=4 or args.rollout_per_worker<2 or args.steps<1 or args.steps%(args.workers*args.rollout_per_worker):
        parser.error('workers 1..4; rollout >=2; steps must be a positive multiple of the complete rollout')
    if args.resume is not None:args.resume=args.resume.resolve()
    if args.init_weights is not None:args.init_weights=args.init_weights.resolve()
    if not args.frozen:freeze_and_reexec(args)
    return train(args)


if __name__=='__main__':raise SystemExit(main())
