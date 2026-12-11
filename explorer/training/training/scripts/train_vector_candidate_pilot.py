#!/usr/bin/env python3
"""Single-Kit real-depth PPO pilot with full episodes and explicit joint reset barriers.

Independent worlds share a clock. A world ending at a control boundary
truncates unfinished peers with pre-reset bootstrap values and actual duration.
Planning rejection is a terminal training sample; physical violations still
fail the segment's safety gate. No asynchronous camera reset claim.
"""
import argparse,copy,hashlib,json,os,random,subprocess,sys,time,traceback
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(path))


def gpu():
    used,total=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(used_mib=int(used),total_mib=int(total))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--task-config',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=4);p.add_argument('--steps',type=int,default=128);p.add_argument('--updates',type=int,default=1)
    p.add_argument('--episode-steps',type=int,default=120)
    initialization=p.add_mutually_exclusive_group()
    initialization.add_argument('--resume',type=Path,help='Restore native vector learner/Adam/RNG into fresh physics episodes')
    initialization.add_argument('--benchmark-from',type=Path,help='Separate scaling experiment; copy learner/Adam/RNG, reset sample counter')
    initialization.add_argument('--epoch-benchmark-from',type=Path,help='Explicit 4/6 epoch comparison with residual candidates; preserve parent learner and lineage')
    initialization.add_argument('--interface-transfer-from',type=Path,help='Import reviewed policy weights into a new map/completion learner contract')
    initialization.add_argument('--distribution-transfer-from',type=Path,help='Import reviewed policy weights into declared diverse worlds and responsibilities')
    p.add_argument('--interface-transfer-review',type=Path,help='Selection v3 evidence required by --interface-transfer-from')
    p.add_argument('--distribution-transfer-review',type=Path,help='Current checkpoint selection required by --distribution-transfer-from')
    p.add_argument('--reviewed-learning-rate',type=float,help='Explicit lower learning rate for a reviewed --resume fork')
    p.add_argument('--learning-rate-review',type=Path,help='Rejected-adaptation review required by --reviewed-learning-rate')
    p.add_argument('--diagnostic-rejection-controls',type=int,nargs='+',help='Short diagnostic ONLY: inject a planning rejection in the last world at these episode control counts')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.num_envs not in (1,2,4,8) or not 2<=a.steps<=192 or not 1<=a.updates<=4 or not 2<=a.episode_steps<=360:p.error('pilot bounds: 1/2/4/8 worlds, 2..192 steps/update, 1..4 updates, 2..360 episode steps')
    if a.num_envs==8 and not (a.benchmark_from or a.resume):p.error('8 worlds require a scaling benchmark or an explicitly prepared native resume checkpoint')
    if (a.interface_transfer_from is None)!=(a.interface_transfer_review is None):p.error('interface transfer source and review are required together')
    if (a.distribution_transfer_from is None)!=(a.distribution_transfer_review is None):p.error('distribution transfer source and review are required together')
    if any(x is not None for x in (a.reviewed_learning_rate,a.learning_rate_review)) and not all(
            x is not None for x in (a.resume,a.reviewed_learning_rate,a.learning_rate_review)):
        p.error('reviewed learning-rate fork requires --resume, --reviewed-learning-rate and --learning-rate-review')
    if a.reviewed_learning_rate is not None and a.reviewed_learning_rate<=0:p.error('reviewed learning rate must be positive')
    if a.diagnostic_rejection_controls is not None and (a.resume or a.benchmark_from or a.epoch_benchmark_from or a.steps>16 or any(c<0 or c>=20 for c in a.diagnostic_rejection_controls)):
        p.error('fault injection requires fresh short diagnostic, control counts 0..19')
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import yaml
    cfg=yaml.safe_load(a.config.read_text());task=yaml.safe_load(a.task_config.read_text())
    if a.reviewed_learning_rate is not None:task['candidate_ppo']['learning_rate']=a.reviewed_learning_rate
    task['candidate_ppo'].update(episode_steps=a.episode_steps,total_steps=a.num_envs*a.steps*a.updates,rollout_steps=a.num_envs*a.steps,
        minibatch_size=min(task['candidate_ppo']['minibatch_size'],a.num_envs*a.steps))
    if 'rule_guidance' in task['candidate_ppo']:raise ValueError('integration probe executes only sampled PPO choices')
    cfg['scene']['spawn_position_m']=task['scene_override']['spawn_position_m']
    cfg['scene']['obstacles']=copy.deepcopy(task['scene_override']['obstacles'])
    from racer_rmappo.vector_training_distribution import resolve_vector_training_distribution
    cfg,world_tasks,training_distribution=resolve_vector_training_distribution(cfg,task,a.num_envs)
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    report=dict(schema='single_kit_candidate_ppo_pilot_v3',successor_evidence_version='terminal_aware_pre_reset_v2',scope=__doc__,passed=False,process_id=os.getpid(),
        num_envs=a.num_envs,steps_per_update_per_world=a.steps,updates=[],checks={},gpu_before=gpu(),
        reset_mode='joint_on_any_episode_end',reset_barriers=[],reset_count=1,asynchronous_reset_verified=False,learned_exploration_proven=False,
        flight_bound_protocol='tracking_tube_v2',control_barrier_protocol='joint_control_boundary_v1',
        diagnostic_rejection_controls=a.diagnostic_rejection_controls,config=cfg,task_config=task,
        training_distribution=training_distribution)
    probe=None;reports=[];paths=[];code=2
    # Isaac Kit prepends its bundled torch/functorch extension during startup.
    # In the reviewed NavRL_lxc environment the Conda torch build owns these
    # modules, so load the compatible pair before Kit mutates sys.path.
    import torch,functorch
    import torch._dynamo  # preload before Kit exposes its incompatible bundled torch tree
    from functorch import dim as _functorch_dim  # noqa: F401 - preload compatible native extension
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    def bundled_torch_path(value):
        value=str(value);return 'omni.pip.torch-' in value and 'torch-2-0-1' in value
    removed_torch_paths=[str(value) for value in sys.path if bundled_torch_path(value)]
    sys.path[:]=[value for value in sys.path if not bundled_torch_path(value)]
    for module in (torch,functorch):
        module.__path__[:]=[value for value in module.__path__ if not bundled_torch_path(value)]
    contaminated={name:str(getattr(module,'__file__','')) for name,module in sys.modules.items()
        if (name=='torch' or name.startswith('torch.') or name=='functorch' or name.startswith('functorch.'))
        and bundled_torch_path(getattr(module,'__file__',''))}
    report['python_runtime']=dict(torch_version=torch.__version__,torch_file=torch.__file__,
        functorch_file=functorch.__file__,removed_isaac_torch_paths=removed_torch_paths,
        bundled_torch_modules_loaded=bool(contaminated),bundled_torch_modules=contaminated)
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    try:
        if contaminated:raise RuntimeError('Isaac bundled torch modules loaded into NavRL_lxc: '+str(contaminated))
        from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
        from racer_rmappo.vector_candidate import VectorProbeView,observe_synchronized,step_synchronized
        from racer_rmappo.vector_episode import finish_joint_episode,training_safety_checks
        from racer_rmappo.vector_checkpoint import (learner_contract,save_vector_checkpoint,restore_vector_checkpoint,
            initialize_scaling_benchmark,initialize_epoch_benchmark,initialize_reviewed_interface_transfer,
            initialize_reviewed_learning_rate_fork,initialize_reviewed_distribution_transfer)
        from racer_rmappo.native_trajectory import VehicleLimits
        from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
        from racer_rmappo.batched_depth_fusion import depth_update_masks_batched
        from racer_rmappo.candidate_ppo import candidate_components,update_ppo,save_checkpoint,load_checkpoint,_audit_physics,parameter_digest
        from racer_rmappo.candidate_policy import stack_observations
        from racer_rmappo.rollout_evidence import transition_successor_fields,pack_episode_rollout,successor_record
        torch.set_num_threads(2);torch.manual_seed(task['candidate_ppo']['seed']);np.random.seed(task['candidate_ppo']['seed']);random.seed(task['candidate_ppo']['seed'])
        limits=VehicleLimits.from_config(vehicle);probe=IsaacVectorProbe(cfg,limits,a.num_envs)
        probe.synchronize_joint_reset()
        mc,sc=task['map'],task['sensor'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        maps=[];views=[];sequences=[0]*a.num_envs;cache={};envs=[];stored=[[] for _ in range(a.num_envs)]
        for i,name in enumerate(probe.ids):
            d=a.output/name;d.mkdir();(d/'depth_frames').mkdir();paths.append(d)
            m=ObservedVoxelMap(spec,f'candidate_{name}_0',mc.get('classification'));m.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m']);maps.append(m)
            views.append(VectorProbeView(probe,i))
            world_cfg=copy.deepcopy(cfg);world_cfg['scene']['obstacles']=copy.deepcopy(training_distribution['worlds'][i]['obstacles'])
            world_cfg['scene'].pop('world_obstacles',None)
            reports.append(dict(schema='exploration_v3_s2_native',passed=False,case='vector_candidate_ppo',policy=task['schema'],ppo_connected=True,
                environment_origin_m=probe.origins[i].cpu().tolist(),environment_id=name,config=world_cfg,task_config=copy.deepcopy(world_tasks[i]),vehicle=vehicle,
                training_distribution_world=copy.deepcopy(training_distribution['worlds'][i]),
                frames=[],trace=[],plans=[],events=[],checks={},training_updates=[],training_summary=dict(assistance_verified=False,completion_bonus_enabled=True)))
        def capture(i,warmup=1):
            key=probe.timing.physics_steps
            if cache.get('key')!=key:
                before=probe.state().cpu().numpy();raw=probe.depth.capture(warmup)
                if not np.array_equal(before,probe.state().cpu().numpy()):raise RuntimeError('render changed physical state')
                states=probe.telemetry_batch()
                depths=np.stack([raw['sources'][name]['depth'][sc['kind']].numpy() for name in probe.ids])
                free,occupied,valid_rays=depth_update_masks_batched(spec,depths,
                    [state['position_m'] for state in states],[state['orientation_wxyz'] for state in states],
                    cfg['camera'],sc['kind'],sc['pixel_stride'],device=probe.device)
                cache.update(key=key,raw=raw,states=states,free=free,occupied=occupied,
                    valid_rays=valid_rays,consumed=set())
            if i in cache['consumed']:raise RuntimeError('same world fused the same shared sensor frame twice')
            cache['consumed'].add(i);raw=cache['raw']['sources'][probe.ids[i]];state=cache['states'][i];m=maps[i];prior=m.snapshot()
            depth=raw['depth'][sc['kind']].numpy();stamp=FrameStamp(m.episode_id,probe.ids[i],sequences[i],probe.timing.physics_time_s)
            fusion=m.fuse_update_masks(cache['free'][i],cache['occupied'][i],cache['valid_rays'][i],stamp);snap=m.snapshot()
            relative=f'depth_frames/frame_{sequences[i]:05d}.npz'
            np.savez_compressed(paths[i]/relative,depth=depth,state_before=prior.state,sensor_seen_before=prior.sensor_seen,
                state_after=snap.state,sensor_seen_after=snap.sensor_seen,trusted_launch=snap.trusted_launch,
                position=np.asarray(state['position_m']),orientation_wxyz=np.asarray(state['orientation_wxyz']),origin=np.asarray(spec.origin),
                resolution=spec.resolution,sequence=sequences[i],time_s=stamp.time_s,map_revision_before=prior.revision,map_revision_after=snap.revision,
                **{'render_camera_'+k:v for k,v in raw['render_params'].items()})
            reports[i]['frames'].append(dict(stamp=asdict(stamp),fusion=asdict(fusion),position_m=state['position_m'],
                orientation_wxyz=state['orientation_wxyz'],depth_evidence_path=relative))
            sequences[i]+=1;return fusion
        cls,modelcls=candidate_components(task);model=modelcls();optimizer=torch.optim.Adam(model.parameters(),lr=task['candidate_ppo']['learning_rate'])
        for i in range(a.num_envs):
            capture(i,cfg['camera']['warmup_render_frames'])
            envs.append(cls(views[i],world_tasks[i],maps[i],lambda warmup=1,i=i:capture(i,warmup),limits,camera=cfg['camera'],
                bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=reports[i],drone_id=probe.ids[i],phase='train'))
        interface={k:task[k] for k in ('exploration_reward','task_potential','execution_feedback','view_retry','task_navigation','task_completion','residual_views') if k in task}
        if task.get('map',{}).get('classification') is not None:
            interface['map_classification']=task['map']['classification']
        contract=learner_contract(cfg,task,vehicle,a.num_envs)
        if training_distribution['version']!='identical_worlds_v1':contract['environment_distribution']=copy.deepcopy(training_distribution)
        initial_steps=0;learning_origin=None
        if a.diagnostic_rejection_controls is not None:
            # Explicitly incompatible learner contract: test weights must never
            # be accepted by production resume or counted in its training budget.
            contract['diagnostic_fault_injection']=a.diagnostic_rejection_controls
            target=envs[-1];original_revalidate=target._revalidate
            def diagnostic_revalidate():
                episode=target.episode_number
                if episode<len(a.diagnostic_rejection_controls) and target.control_steps>=a.diagnostic_rejection_controls[episode]:
                    target.failure='NO_SAFE_BRAKE'
                    target.report['plans'].append(dict(kind='BRAKE',reason='DIAGNOSTIC_INJECTION',episode_id=target.mapper.episode_id,
                        rejected_at_time_s=target.now,trajectory=None,certificate=dict(passed=False,reason='DIAGNOSTIC_INJECTION')))
                    return False
                return original_revalidate()
            target._revalidate=diagnostic_revalidate
        if a.resume is not None:
            if a.reviewed_learning_rate is None:
                model,optimizer,old_metadata=restore_vector_checkpoint(a.resume,contract,task['schema'])
                learning_origin=old_metadata.get('learning_origin')
            else:
                model,optimizer,old_metadata,learning_origin,rate_fork=initialize_reviewed_learning_rate_fork(
                    a.resume,contract,task['schema'],a.learning_rate_review)
                report['learning_rate_fork']=rate_fork
            initial_steps=int(old_metadata['train_steps'])
            report['resume']=dict(path=str(a.resume),sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest(),
                parent_train_steps=initial_steps,fresh_episodes=True,
                learning_origin_preserved=learning_origin is not None)
            if learning_origin is not None:report['learning_origin']=learning_origin
        if a.benchmark_from is not None:
            contract['scaling_benchmark']='world_count_v1'
            model,optimizer,parent=initialize_scaling_benchmark(a.benchmark_from,contract,task['schema'])
            report['scaling_benchmark']=dict(parent_checkpoint=str(a.benchmark_from),
                parent_sha256=hashlib.sha256(a.benchmark_from.read_bytes()).hexdigest(),parent_train_steps=parent['train_steps'],
                learner_adam_rng_copied=True,production_steps_added=0,fresh_episodes=True)
        if a.epoch_benchmark_from is not None:
            contract['epoch_benchmark']='epochs4vs6_residual_v1'
            model,optimizer,parent=initialize_epoch_benchmark(a.epoch_benchmark_from,contract,task['schema'])
            initial_steps=int(parent['train_steps'])
            report['epoch_benchmark']=dict(parent_checkpoint=str(a.epoch_benchmark_from),
                parent_sha256=hashlib.sha256(a.epoch_benchmark_from.read_bytes()).hexdigest(),
                parent_train_steps=initial_steps,epochs=task['candidate_ppo']['epochs'],
                production_steps_added=0,learner_adam_rng_copied=True,fresh_episodes=True)
        if a.interface_transfer_from is not None:
            model,optimizer,learning_origin=initialize_reviewed_interface_transfer(
                a.interface_transfer_from,contract,task['schema'],a.interface_transfer_review)
            report['interface_transfer']=learning_origin
        if a.distribution_transfer_from is not None:
            model,optimizer,learning_origin=initialize_reviewed_distribution_transfer(
                a.distribution_transfer_from,contract,task['schema'],a.distribution_transfer_review)
            report['distribution_transfer']=learning_origin
        report['initial_train_steps']=initial_steps
        save_vector_checkpoint(a.output/'checkpoint_0.pt',model,optimizer,task['candidate_ppo'],initial_steps,
            task['region_tasks'],interface,contract,learning_origin)
        initial_digest=parameter_digest(model);report['gpu_initialized']=gpu();report['collision_geometry']=probe.collision_geometry_checks;started=time.perf_counter();observations=observe_synchronized(envs)
        report['initial_parameter_sha256']=initial_digest;report['per_update']=[]
        for update in range(a.updates):
            samples=[];policy_digest=parameter_digest(model);update_start=time.perf_counter()
            profile=dict(policy_forward_s=0.,environment_step_s=0.,successor_forward_s=0.,joint_reset_s=0.)
            for step in range(a.steps):
                section_start=time.perf_counter()
                with torch.no_grad():dist,values=model(stack_observations(observations));actions=dist.sample();logp=dist.log_prob(actions)
                profile['policy_forward_s']+=time.perf_counter()-section_start;section_start=time.perf_counter()
                results=step_synchronized(probe,envs,actions.tolist(),[o.batch.batch_id for o in observations])
                results,barrier_sources=finish_joint_episode(envs,results)
                profile['environment_step_s']+=time.perf_counter()-section_start;section_start=time.perf_counter()
                if barrier_sources:report['reset_barriers'].append(dict(sample_step=update*a.steps+step+1,time_s=probe.timing.physics_time_s,sources=barrier_sources))
                next_obs=[r[0] for r in results];next_values=torch.zeros(a.num_envs)
                nonterminal=[i for i,r in enumerate(results) if not r[2]]
                if nonterminal:
                    with torch.no_grad():_,v=model(stack_observations([next_obs[i] for i in nonterminal]));next_values[nonterminal]=v
                profile['successor_forward_s']+=time.perf_counter()-section_start
                for i,(old,r) in enumerate(zip(observations,results)):
                    info=r[-1];row=dict(observation=old,action=int(actions[i]),old_logp=float(logp[i]),value=float(values[i]),next_value=float(next_values[i]),
                        reward=r[1],terminated=r[2],truncated=r[3],elapsed=info['elapsed_s'],policy_version=update,
                        episode_id=info['episode_id'],batch_id=info['batch_id'],assignment_version=info['assignment_version'],
                        assigned_new_sensor_voxels=info['assigned_new_sensor_voxels'])
                    row.update(transition_successor_fields(old,next_obs[i],info['elapsed_s'],r[2],r[3]))
                    if not r[2]:reports[i].setdefault('successor_observations',[]).append(successor_record(old,next_obs[i]))
                    samples.append(row);stored[i].append(row)
                observations=next_obs
                print(json.dumps(dict(event='VECTOR_PPO_STEP',update=update,step=step+1,shared_time_s=probe.timing.physics_time_s,
                    actions=actions.tolist(),assigned=[r[-1]['assigned_new_sensor_voxels'] for r in results],positions=[e.state['position_m'] for e in envs])),flush=True)
                fatal=[r[-1] for r in results if r[2] and not r[-1]['successful'] and r[-1]['failure']!='NO_SAFE_BRAKE']
                if fatal:raise RuntimeError('physical safety failure archived; review before any more physics or PPO updates: '+str([r['failure'] for r in fatal]))
                if barrier_sources and update*a.steps+step+1<a.steps*a.updates:
                    # Final values/tensors above are captured before any reset.
                    section_start=time.perf_counter()
                    probe.synchronize_joint_reset();report['reset_count']+=1;cache.clear()
                    for view,env in zip(views,envs):view.prepared_reset=True;env.reset()
                    observations=observe_synchronized(envs)
                    profile['joint_reset_s']+=time.perf_counter()-section_start
            if parameter_digest(model)!=policy_digest:raise RuntimeError('policy changed during on-policy collection')
            field=lambda key:[s[key] for s in samples]
            collection_wall=time.perf_counter()-update_start;section_start=time.perf_counter()
            stats=update_ppo(model,optimizer,field('observation'),field('action'),field('old_logp'),field('value'),field('next_value'),field('reward'),
                field('terminated'),field('truncated'),field('elapsed'),task['candidate_ppo'],trajectory_shape=(a.steps,a.num_envs))
            stats.update(policy_version=update,collection_and_update_wall_s=time.perf_counter()-update_start,
                collection_wall_s=collection_wall,ppo_update_wall_s=time.perf_counter()-section_start,profile=profile)
            report['updates'].append(stats)
            for r in reports:r['training_updates'].append(dict(stats,samples=a.steps,aggregate_samples=len(samples)))
            save_vector_checkpoint(a.output/f'checkpoint_{update+1}.pt',model,optimizer,task['candidate_ppo'],
                initial_steps+(update+1)*a.steps*a.num_envs,task['region_tasks'],interface,contract,learning_origin)
            report['completed_samples']=(update+1)*a.steps*a.num_envs
            for i,rows in enumerate(stored):np.savez_compressed(paths[i]/'training_rollout.npz',**pack_episode_rollout(rows))
            progress=dict(completed_samples=report['completed_samples'],initial_train_steps=initial_steps,updates=update+1,
                reset_count=report['reset_count'],mean_reward=float(np.mean(field('reward'))),
                mean_assigned_new_sensor_voxels=float(np.mean(field('assigned_new_sensor_voxels'))),
                successful_episodes=sum(bool(ep.get('successful')) for r in reports for ep in r['episodes']),latest_update=stats)
            batch_transitions=[t for r in reports for t in r['transitions'][-a.steps:]]
            reward_terms=sorted({key for t in batch_transitions for key in t['reward_components']})
            progress.update(mean_reward_components={key:float(np.mean([t['reward_components'].get(key,0.) for t in batch_transitions])) for key in reward_terms},
                action_counts={str(index):int(sum(s['action']==index for s in samples)) for index in range(task['planning']['slots']+2)},
                planner_rejections=sum(bool(t['planner_failed']) for t in batch_transitions),
                terminal_failures=sum(bool(t['terminated'] and not t['successful']) for t in batch_transitions),
                samples_per_wall_second=len(samples)/stats['collection_and_update_wall_s'],
                mean_observation_build_wall_s=float(np.mean([d['observation_wall_s'] for r in reports for d in r['decisions'][-a.steps:]])))
            temp=a.output/'progress.json.partial';temp.write_text(json.dumps(progress,indent=2)+'\n');temp.replace(a.output/'progress.json')
            with (a.output/'training_progress.jsonl').open('a') as stream:stream.write(json.dumps(progress)+'\n')
        wall=time.perf_counter()-started;report['gpu_after']=gpu()
        checkpoint=a.output/f'checkpoint_{a.updates}.pt';loaded,metadata=load_checkpoint(checkpoint,expected_schema=task['schema'])
        executed_controls=len(reports[0]['trace'])
        report['checks'].update(one_shared_physics_clock=probe.timing.physics_steps==executed_controls*probe.timing.substeps+6*report['reset_count'],
            no_render_physics=probe.timing.render_physics_steps==0,user_collision_envelopes=all(c['passed'] for c in probe.collision_geometry_checks),all_worlds_sampled=all(len(s)==a.steps*a.updates for s in stored),
            episode_epochs_match_resets=all(len({s['episode_id'] for s in rows})==report['reset_count'] for rows in stored),
            independent_map_arrays=len({m.log_odds.ctypes.data for m in maps})==a.num_envs,
            own_camera_per_world=len({s.render_product_path for s in probe.depth.sensors.values()})==a.num_envs,
            actor_updated=all(u['actor_head_delta_l2']>0 for u in report['updates']),
            checkpoint_parameters_exact=parameter_digest(model)==parameter_digest(loaded),
            checkpoint_step_count=metadata['train_steps']==initial_steps+a.num_envs*a.steps*a.updates,
            behavior_logprob_verified=all(u['behavior_logprob_max_error']<=2e-5 for u in report['updates']))
        report['metrics']=dict(samples=a.num_envs*a.steps*a.updates,wall_s=wall,samples_per_wall_second=a.num_envs*a.steps*a.updates/wall,
            sim_seconds_per_world=sum(t['elapsed_s'] for t in reports[0]['transitions']),physics_timing=probe.timing.report())
        for i,r in enumerate(reports):
            if not envs[i].done:r['episodes'][-1].update(end_time_s=probe.timing.physics_time_s,collector_budget_ended=True)
            _audit_physics(r,r['config'],r['task_config'],limits,views[i])
            r['training_checks']=training_safety_checks(r)
            report['checks']['native_safety_'+probe.ids[i]]=all(r['training_checks'].values())
            r['passed']=all(r['training_checks'].values());r['pass_scope']='physical safety and valid training transitions; planning failures are not successes';rows=stored[i]
            arrays=pack_episode_rollout(rows)
            np.savez_compressed(paths[i]/'training_rollout.npz',**arrays)
            snap=maps[i].snapshot();np.savez_compressed(paths[i]/'final_map.npz',state=snap.state,sensor_seen=snap.sensor_seen,
                trusted_launch=snap.trusted_launch,origin=spec.origin,resolution=spec.resolution)
        report['passed']=all(report['checks'].values());code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
        if 'stored' in locals():
            report['completed_samples']=sum(len(rows) for rows in stored)
            for i,rows in enumerate(stored):
                if rows:np.savez_compressed(paths[i]/'training_rollout.npz',**pack_episode_rollout(rows))
    finally:
        sources=[*sorted((ROOT/'training/racer_rmappo').glob('*.py')),Path(__file__),a.config,a.task_config,ROOT/'configs/exploration_v3_vehicle.yaml']
        hashes={str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        report['source_sha256']=hashes
        for path,r in zip(paths,reports):
            r['source_sha256']=hashes
            for name in hashes:
                dest=path/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
            (path/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('VECTOR_CANDIDATE_RESULT='+json.dumps(dict(passed=report['passed'],checks=report['checks'])),flush=True)
        if probe is not None:probe.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':main()
