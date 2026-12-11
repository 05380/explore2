#!/usr/bin/env python3
"""Bounded single-Kit, multi-world real-depth candidate PPO integration check.

Uses joint episode resets. An asynchronous terminal aborts this diagnostic;
production partial-reset scheduling and long training are deliberately not claimed.
"""
import argparse,copy,hashlib,json,os,subprocess,sys,time,traceback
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
    p.add_argument('--num-envs',type=int,default=4);p.add_argument('--steps',type=int,default=16);p.add_argument('--updates',type=int,default=2)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.num_envs not in (1,2,4) or not 2<=a.steps<=16 or not 1<=a.updates<=2:p.error('bounded diagnostic only: 1/2/4 worlds, 2..16 steps, 1..2 updates')
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import yaml
    cfg=yaml.safe_load(a.config.read_text());task=yaml.safe_load(a.task_config.read_text())
    task['candidate_ppo'].update(episode_steps=a.steps,total_steps=a.num_envs*a.steps*a.updates,rollout_steps=a.num_envs*a.steps,
        minibatch_size=min(64,a.num_envs*a.steps),epochs=2)
    if 'rule_guidance' in task['candidate_ppo']:raise ValueError('integration probe executes only sampled PPO choices')
    cfg['scene']['spawn_position_m']=task['scene_override']['spawn_position_m']
    cfg['scene']['obstacles']=copy.deepcopy(task['scene_override']['obstacles'])
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    report=dict(schema='single_kit_candidate_ppo_diagnostic_v2',successor_evidence_version='pre_reset_successor_v1',scope=__doc__,passed=False,process_id=os.getpid(),
        num_envs=a.num_envs,steps_per_update_per_world=a.steps,updates=[],checks={},gpu_before=gpu(),
        reset_mode='joint_only',asynchronous_reset_verified=False,learned_exploration_proven=False,config=cfg,task_config=task)
    probe=None;reports=[];paths=[];code=2
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    try:
        import torch
        from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
        from racer_rmappo.vector_candidate import VectorProbeView,observe_synchronized,step_synchronized
        from racer_rmappo.native_trajectory import VehicleLimits
        from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
        from racer_rmappo.batched_depth_fusion import depth_update_masks_batched
        from racer_rmappo.candidate_ppo import candidate_components,update_ppo,save_checkpoint,load_checkpoint,_audit_physics,parameter_digest
        from racer_rmappo.candidate_policy import stack_observations
        from racer_rmappo.rollout_evidence import successor_fields,pack_rollout,successor_record
        torch.set_num_threads(2);torch.manual_seed(task['candidate_ppo']['seed']);np.random.seed(task['candidate_ppo']['seed'])
        limits=VehicleLimits.from_config(vehicle);probe=IsaacVectorProbe(cfg,limits,a.num_envs)
        probe.synchronize_joint_reset()
        mc,sc=task['map'],task['sensor'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        maps=[];views=[];sequences=[0]*a.num_envs;cache={};envs=[];stored=[[] for _ in range(a.num_envs)]
        for i,name in enumerate(probe.ids):
            d=a.output/name;d.mkdir();(d/'depth_frames').mkdir();paths.append(d)
            m=ObservedVoxelMap(spec,f'candidate_{name}_0',mc.get('classification'));m.add_surveyed_launch_box(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m']);maps.append(m)
            views.append(VectorProbeView(probe,i))
            reports.append(dict(schema='exploration_v3_s2_native',passed=False,case='vector_candidate_ppo',policy=task['schema'],ppo_connected=True,
                environment_origin_m=probe.origins[i].cpu().tolist(),environment_id=name,config=copy.deepcopy(cfg),task_config=copy.deepcopy(task),vehicle=vehicle,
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
            envs.append(cls(views[i],task,maps[i],lambda warmup=1,i=i:capture(i,warmup),limits,camera=cfg['camera'],
                bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=reports[i],drone_id=probe.ids[i],phase='train'))
        interface={k:task[k] for k in ('exploration_reward','task_potential','execution_feedback','task_navigation','task_completion') if k in task}
        if task.get('map',{}).get('classification') is not None:
            interface['map_classification']=task['map']['classification']
        save_checkpoint(a.output/'checkpoint_0.pt',model,optimizer,task['candidate_ppo'],0,task['region_tasks'],interface)
        initial_digest=parameter_digest(model);report['gpu_initialized']=gpu();report['collision_geometry']=probe.collision_geometry_checks;started=time.perf_counter();observations=observe_synchronized(envs)
        report['initial_parameter_sha256']=initial_digest;report['per_update']=[]
        for update in range(a.updates):
            if update:
                # Compute preceding timeout bootstraps BEFORE this joint reset.
                probe.synchronize_joint_reset();cache.clear()
                for v,e in zip(views,envs):v.prepared_reset=True;e.reset()
                observations=observe_synchronized(envs)
            samples=[];policy_digest=parameter_digest(model);update_start=time.perf_counter()
            for step in range(a.steps):
                with torch.no_grad():dist,values=model(stack_observations(observations));actions=dist.sample();logp=dist.log_prob(actions)
                results=step_synchronized(probe,envs,actions.tolist(),[o.batch.batch_id for o in observations])
                next_obs=[r[0] for r in results]
                if any(r[2] for r in results):raise RuntimeError('terminal world needs production partial reset; diagnostic stops without fake data')
                with torch.no_grad():_,next_values=model(stack_observations(next_obs))
                for i,(old,r) in enumerate(zip(observations,results)):
                    info=r[-1];row=dict(observation=old,action=int(actions[i]),old_logp=float(logp[i]),value=float(values[i]),next_value=float(next_values[i]),
                        reward=r[1],terminated=r[2],truncated=r[3],elapsed=info['elapsed_s'],policy_version=update,
                        episode_id=info['episode_id'],batch_id=info['batch_id'],assignment_version=info['assignment_version'],
                        assigned_new_sensor_voxels=info['assigned_new_sensor_voxels'])
                    row.update(successor_fields(old,next_obs[i],info['elapsed_s']))
                    reports[i].setdefault('successor_observations',[]).append(successor_record(old,next_obs[i]))
                    samples.append(row);stored[i].append(row)
                observations=next_obs
                print(json.dumps(dict(event='VECTOR_PPO_STEP',update=update,step=step+1,shared_time_s=probe.timing.physics_time_s,
                    actions=actions.tolist(),assigned=[r[-1]['assigned_new_sensor_voxels'] for r in results],positions=[e.state['position_m'] for e in envs])),flush=True)
            if parameter_digest(model)!=policy_digest:raise RuntimeError('policy changed during on-policy collection')
            field=lambda key:[s[key] for s in samples]
            stats=update_ppo(model,optimizer,field('observation'),field('action'),field('old_logp'),field('value'),field('next_value'),field('reward'),
                field('terminated'),field('truncated'),field('elapsed'),task['candidate_ppo'],trajectory_shape=(a.steps,a.num_envs))
            stats.update(policy_version=update,collection_and_update_wall_s=time.perf_counter()-update_start)
            report['updates'].append(stats)
            for r in reports:r['training_updates'].append(dict(stats,samples=a.steps,aggregate_samples=len(samples)))
            save_checkpoint(a.output/f'checkpoint_{update+1}.pt',model,optimizer,task['candidate_ppo'],(update+1)*a.steps*a.num_envs,task['region_tasks'],interface)
        wall=time.perf_counter()-started;report['gpu_after']=gpu()
        checkpoint=a.output/f'checkpoint_{a.updates}.pt';loaded,metadata=load_checkpoint(checkpoint,expected_schema=task['schema'])
        report['checks'].update(one_shared_physics_clock=probe.timing.physics_steps==a.updates*(a.steps*120+6),
            no_render_physics=probe.timing.render_physics_steps==0,user_collision_envelopes=all(c['passed'] for c in probe.collision_geometry_checks),all_worlds_sampled=all(len(s)==a.steps*a.updates for s in stored),
            episode_epochs_match_updates=all(len({s['episode_id'] for s in rows})==a.updates for rows in stored),
            independent_map_arrays=len({m.log_odds.ctypes.data for m in maps})==a.num_envs,
            own_camera_per_world=len({s.render_product_path for s in probe.depth.sensors.values()})==a.num_envs,
            actor_updated=all(u['actor_head_delta_l2']>0 for u in report['updates']),
            checkpoint_parameters_exact=parameter_digest(model)==parameter_digest(loaded),
            checkpoint_step_count=metadata['train_steps']==a.num_envs*a.steps*a.updates,
            behavior_logprob_verified=all(u['behavior_logprob_max_error']<=2e-5 for u in report['updates']))
        report['metrics']=dict(samples=a.num_envs*a.steps*a.updates,wall_s=wall,samples_per_wall_second=a.num_envs*a.steps*a.updates/wall,
            sim_seconds_per_world=a.steps*a.updates,physics_timing=probe.timing.report())
        for i,r in enumerate(reports):
            _audit_physics(r,cfg,task,limits,views[i]);report['checks']['native_safety_'+probe.ids[i]]=all(r['checks'].values())
            r['passed']=all(r['checks'].values());rows=stored[i]
            arrays=pack_rollout(rows)
            np.savez_compressed(paths[i]/'training_rollout.npz',**arrays)
            snap=maps[i].snapshot();np.savez_compressed(paths[i]/'final_map.npz',state=snap.state,sensor_seen=snap.sensor_seen,
                trusted_launch=snap.trusted_launch,origin=spec.origin,resolution=spec.resolution)
        report['passed']=all(report['checks'].values());code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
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
