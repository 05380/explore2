"""Small, independent categorical PPO for frozen observed-map candidate batches.

This smoke trainer verifies on-policy data flow, not exploration competence.
No scene geometry is exposed to actor, critic, reward or action selection.
"""
import json
import copy
import hashlib
import math
import time
import numpy as np
import torch
from .candidate_policy import SCHEMA,TENSOR_KEYS,CandidateActorCritic,stack_observations,elapsed_gae


def update_ppo(model,optimizer,observations,actions,old_logp,values,next_values,rewards,terminated,truncated,elapsed,cfg,*,trajectory_shape=None,guidance_actions=None,guidance_coefficient=0.):
    device=next(model.parameters()).device
    obs=stack_observations(observations,device)
    actions=torch.as_tensor(actions,dtype=torch.long,device=device)
    cast=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    old_logp,values,next_values,rewards,elapsed=map(cast,(old_logp,values,next_values,rewards,elapsed))
    terminated=torch.as_tensor(terminated,dtype=torch.bool,device=device)
    truncated=torch.as_tensor(truncated,dtype=torch.bool,device=device)
    with torch.no_grad():
        d,_=model(obs)
        error=float((d.log_prob(actions)-old_logp).abs().max())
    if error>2e-5:raise RuntimeError(f'rollout behavior probabilities changed before update: {error}')
    if trajectory_shape is None:
        advantage,returns=elapsed_gae(rewards,values,next_values,terminated,truncated,elapsed,cfg['gamma'],cfg['gae_lambda'])
    else:
        # Time-major [T, N] keeps N independent GAE tails. Never flatten workers
        # into one fictitious trajectory or alter actual timeout flags.
        if (len(trajectory_shape)!=2 or any(type(n) is not int or n<1 for n in trajectory_shape)
                or math.prod(trajectory_shape)!=len(actions)):
            raise ValueError('invalid parallel trajectory shape')
        fields=[x.reshape(trajectory_shape) for x in (rewards,values,next_values,terminated,truncated,elapsed)]
        advantage,returns=elapsed_gae(*fields,cfg['gamma'],cfg['gae_lambda'])
        advantage,returns=advantage.flatten(),returns.flatten()
    guided=guidance_actions is not None
    if (cfg.get('rule_guidance') is not None)!=guided:
        raise ValueError('explicit guidance config and saved teacher labels must be supplied together')
    if not math.isfinite(guidance_coefficient) or guidance_coefficient<0 or (not guided and guidance_coefficient!=0):
        raise ValueError('invalid guidance coefficient')
    if guided:
        from .rule_guidance import guidance_nll,guidance_coefficient as validate_guidance
        validate_guidance(cfg,0)
        targets=torch.as_tensor(guidance_actions,device=device,dtype=torch.long)
        # Validate all labels before any optimizer mutation, including zero-weight phases.
        with torch.no_grad():initial_guidance_nll=float(guidance_nll(d,targets,obs['action_mask']))
    advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)
    before={k:p.detach().clone() for k,p in model.named_parameters()}
    logs=[];kl_backtracks=0;kl_stopped=False;minimum_lr_scale=1.
    guard=guided and guidance_coefficient>0
    choice_rows=obs['action_mask'][:,:-2].sum(1)>1
    def choice_kl():
        with torch.no_grad():
            divergence=torch.distributions.kl_divergence(d,model(obs)[0])
            return float(divergence[choice_rows].mean()) if choice_rows.any() else 0.
    for _ in range(cfg['epochs']):
        if kl_stopped:break
        for idx in torch.randperm(len(actions),device=device).split(cfg['minibatch_size']):
            distribution,prediction=model({k:v[idx] for k,v in obs.items()})
            logratio=distribution.log_prob(actions[idx])-old_logp[idx];ratio=logratio.exp()
            policy=-torch.minimum(ratio*advantage[idx],ratio.clamp(1-cfg['clip_ratio'],1+cfg['clip_ratio'])*advantage[idx]).mean()
            value=.5*(prediction-returns[idx]).square().mean();entropy=distribution.entropy().mean()
            loss=policy+cfg['value_coef']*value-cfg['entropy_coef']*entropy
            if guided and guidance_coefficient>0:
                loss=loss+guidance_coefficient*guidance_nll(distribution,targets[idx],obs['action_mask'][idx])
            if not torch.isfinite(loss):raise RuntimeError('nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
            if guard:
                # Reject an oversized auxiliary update, including its Adam moments.
                parameters=copy.deepcopy(model.state_dict());adam=copy.deepcopy(optimizer.state_dict())
                rates=[group['lr'] for group in optimizer.param_groups]
                accepted=False
                for attempt in range(8):
                    if attempt:
                        model.load_state_dict(parameters);optimizer.load_state_dict(copy.deepcopy(adam))
                    scale=2.**(-attempt)
                    for group,rate in zip(optimizer.param_groups,rates):group['lr']=rate*scale
                    optimizer.step()
                    if choice_kl()<=float(cfg['rule_guidance']['max_choice_kl'])+1e-8:
                        minimum_lr_scale=min(minimum_lr_scale,scale);accepted=True;break
                    kl_backtracks+=1
                for group,rate in zip(optimizer.param_groups,rates):group['lr']=rate
                if not accepted:
                    model.load_state_dict(parameters);optimizer.load_state_dict(copy.deepcopy(adam))
                    kl_stopped=True;break
            else:optimizer.step()
            logs.append(dict(policy_loss=float(policy.detach()),value_loss=float(value.detach()),entropy=float(entropy.detach()),
                grad_norm=float(grad),approx_kl=float(((ratio-1)-logratio).mean().detach()),
                clip_fraction=float(((ratio-1).abs()>cfg['clip_ratio']).float().mean().detach())))
    if not logs:raise RuntimeError('PPO update accepted no minibatch; inspect guidance KL budget')
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('nonfinite PPO parameters')
    delta=sum(float((p.detach()-before[k]).square().sum()) for k,p in model.named_parameters())**.5
    actor_delta=sum(float((p.detach()-before[k]).square().sum()) for k,p in model.named_parameters() if k.startswith(('pose_logit','special_logits')))**.5
    result=dict(behavior_logprob_max_error=error,parameter_delta_l2=delta,actor_head_delta_l2=actor_delta,
        samples=len(actions),minibatch_updates=len(logs),**{k:float(np.mean([r[k] for r in logs])) for k in logs[0]})
    # Separate actual pose-choice rows from long masked CONTINUE stretches.
    # Read-only diagnostics: no extra optimizer step, sampling or RNG use.
    with torch.no_grad():
        after_distribution=model(obs)[0]
        result.update(pose_choice_samples=int(choice_rows.sum()),exact_choice_kl_after=choice_kl(),
            choice_entropy_before=float(d.entropy()[choice_rows].mean()) if choice_rows.any() else None,
            choice_entropy_after=float(after_distribution.entropy()[choice_rows].mean()) if choice_rows.any() else None)
    if guided:
        with torch.no_grad():after_guidance_nll=float(guidance_nll(model(obs)[0],targets,obs['action_mask']))
        result.update(guidance_coefficient=guidance_coefficient,teacher_choice_count=int((targets>=0).sum()),
            teacher_nll_before=initial_guidance_nll,teacher_nll_after=after_guidance_nll,teacher_actions_executed=False,
            exact_choice_kl_after=choice_kl(),guidance_kl_guard_active=guard,guidance_kl_backtracks=kl_backtracks,
            guidance_kl_stopped=kl_stopped,guidance_minimum_lr_scale=minimum_lr_scale)
    return result


def save_checkpoint(path,model,optimizer,cfg,steps,region_config=None,interface_config=None):
    from .outcome_policy import SCHEMA as OUTCOME_SCHEMA
    from .execution_feedback import RESULT_FIELDS,ACTIVE_FIELDS,GRAPH_FIELDS
    from .task_navigation import SCHEMA as NAVIGATION_SCHEMA,PHASE_FIELDS
    from .task_completion import SCHEMA as COMPLETION_SCHEMA,FIELDS as COMPLETION_FIELDS
    feedback_fields=(dict(candidate=RESULT_FIELDS,ego_last_result=RESULT_FIELDS,ego_active=ACTIVE_FIELDS,ego_graph=GRAPH_FIELDS)
        if model.policy_schema in (OUTCOME_SCHEMA,NAVIGATION_SCHEMA,COMPLETION_SCHEMA) else None)
    progress_config=(interface_config or {}).get('exploration_reward')
    reward_description=('weighted assigned + shared actual novelty / 500; costs as candidate v1; no completion bonus' if region_config else
        'new non-prior sensor voxels/500 - time*.02 - path*.02 - switch*.1 - reject*.2 - override*.2 - terminal*10')
    if progress_config is not None:
        from .exploration_reward import MeasuredProgressReward
        MeasuredProgressReward.from_config(progress_config)
        reward_description+='; '+progress_config['version']+': first-connected observed safe volume, initial excluded and episode-deduplicated; equal voluntary POSE/WAIT abandonment cost'
        if progress_config['version']=='measured_progress_arrival_v2':
            reward_description=reward_description.replace('no completion bonus','bounded first spatial-cell arrival bonus; arrival is not information gain')
    potential_config=(interface_config or {}).get('task_potential')
    if potential_config is not None:
        from .task_potential import TaskPotential
        TaskPotential.from_config(potential_config,cfg['gamma'])
        reward_description+='; discounted fixed-assignment potential from actual telemetry; no coverage credit'
    if (interface_config or {}).get('task_completion') is not None:
        reward_description+='; sensor-observed and classified entire fixed task, stable completion after settled arrival; success bonus once and zero terminal bootstrap; no failure cost on success'
    map_classification=(interface_config or {}).get('map_classification')
    torch.save(dict(schema=model.policy_schema,model_config=model.model_config,model=model.state_dict(),region_config=region_config,
        optimizer=optimizer.state_dict(),training_config=cfg,train_steps=steps,interface_config=interface_config,execution_feedback_fields=feedback_fields,
        task_navigation_protocol=(interface_config or {}).get('task_navigation'),
        task_phase_fields=PHASE_FIELDS if model.policy_schema in (NAVIGATION_SCHEMA,COMPLETION_SCHEMA) else None,
        task_completion_protocol=(interface_config or {}).get('task_completion'),
        task_completion_fields=COMPLETION_FIELDS if model.policy_schema==COMPLETION_SCHEMA else None,
        map_classification_protocol=map_classification,
        training_auxiliary=cfg.get('rule_guidance'),
        action_semantics='64 frozen pose slots, CONTINUE, WAIT; batch_id required',
        observation_semantics=('received observed map, surveyed prior, own telemetry and assigned task geometry' if region_config else
        'received observed map, surveyed prior and own telemetry only')+('; episode-local measured execution results and observed-map reachability' if feedback_fields else ''),
        reward_semantics=reward_description,reward_protocol=progress_config,task_potential_protocol=potential_config),path)


def load_checkpoint(path,device='cpu',expected_schema=None):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    from .region_policy import SCHEMA as REGION_SCHEMA,RegionActorCritic
    from .outcome_policy import SCHEMA as OUTCOME_SCHEMA,OutcomeActorCritic
    from .task_navigation import SCHEMA as NAVIGATION_SCHEMA,TaskNavigationActorCritic
    from .task_completion import SCHEMA as COMPLETION_SCHEMA,TaskCompletionActorCritic
    schema=checkpoint.get('schema')
    classes={SCHEMA:CandidateActorCritic,REGION_SCHEMA:RegionActorCritic,OUTCOME_SCHEMA:OutcomeActorCritic,NAVIGATION_SCHEMA:TaskNavigationActorCritic,COMPLETION_SCHEMA:TaskCompletionActorCritic}
    if schema not in classes or (expected_schema is not None and schema!=expected_schema):
        raise ValueError('incompatible candidate policy schema; explicit versioned policy contract required')
    model_class=classes[schema]
    model=model_class(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    return model,checkpoint


def _audit_physics(report,cfg,task,limits,probe):
    # Independent post-execution evaluation ONLY. Never fed into PPO inputs/reward.
    from .scene_clearance import PROTOCOL, surface_gap_bounds
    physical=[s for row in report['trace'] for s in row['substeps']]
    if not physical:raise RuntimeError('no physical execution samples')
    positions=np.array([s['position_m'] for s in physical]);velocities=np.array([s['velocity_mps'] for s in physical])
    gaps=surface_gap_bounds(positions,cfg['scene']['obstacles'],limits.radius)
    report['clearance_audit_protocol']=PROTOCOL
    metrics=dict(min_actual_surface_gap_lower_bound_m=float(gaps.min()),
        min_enclosing_box_surface_gap_lower_bound_m=float(surface_gap_bounds(positions,cfg['scene']['obstacles'],limits.radius,enclosing_box=True).min()),
        max_actual_speed_mps=float(np.linalg.norm(velocities,axis=1).max()),
        max_actual_ascent_mps=float(max(0.,velocities[:,2].max())),max_actual_descent_mps=float(max(0.,-velocities[:,2].min())),
        max_actual_acceleration_mps2=max(s['acceleration_mps2'] for s in physical),
        max_actual_yaw_rate_rps=max(abs(s['yaw_rate_rps']) for s in physical),
        max_tracking_error_m=max(s['tracking_error_m'] for s in physical),
        observation_latency_p95_s=float(np.quantile([d['observation_wall_s'] for d in report['decisions']],.95)))
    lower,upper=np.array(task['map']['surveyed_launch_min_m']),np.array(task['map']['surveyed_launch_max_m'])
    for episode in report['episodes']:
        rows=[r for r in report['trace'] if r['episode_id']==episode['episode_id']]
        subs=[s for r in rows for s in r['substeps']]
        pts=np.array([episode['initial_position_m'],*[s['position_m'] for s in subs]])
        outside=np.any((pts[1:]<lower)|(pts[1:]>upper),axis=1);streak=longest=0
        for flag in outside:streak=streak+1 if flag else 0;longest=max(longest,streak)
        transitions=[t for t in report['transitions'] if t['episode_id']==episode['episode_id']]
        episode.update(path_length_m=float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()),
            max_excursion_m=float(np.linalg.norm(pts-pts[0],axis=1).max()),
            longest_outside_launch_s=longest*probe.physics_dt,
            new_sensor_voxels=sum(t['new_sensor_voxels'] for t in transitions),
            completed_goals=sum(t['completed_goals'] for t in transitions),
            return_sum=sum(t['reward'] for t in transitions),decisions=len(transitions))
    checks=dict(obstacle_gap=metrics['min_actual_surface_gap_lower_bound_m']>=limits.obstacle_gap,
        actual_speed=metrics['max_actual_speed_mps']<=limits.speed,
        actual_vertical_speed=metrics['max_actual_ascent_mps']<=limits.ascent and metrics['max_actual_descent_mps']<=limits.descent,
        actual_acceleration=metrics['max_actual_acceleration_mps2']<=limits.acceleration,
        actual_yaw_rate=metrics['max_actual_yaw_rate_rps']<=limits.yaw_rate,
        tracking_within_margin=metrics['max_tracking_error_m']<=task['planning']['tracking_margin_m'],
        no_safety_abort=not any(t['terminated'] and not t.get('successful',False) for t in report['transitions']),
        no_collision_or_oob=all(r['finite'] and not r['collision'] and not r['out_of_bounds'] for r in report['trace']),
        timing=probe.timing.report()['valid'])
    report['metrics']=metrics;report['checks'].update(checks);report['physics_timing']=probe.timing.report()


def candidate_components(task):
    from .outcome_policy import SCHEMA as OUTCOME_SCHEMA,OutcomeActorCritic
    from .task_navigation import SCHEMA as NAVIGATION_SCHEMA,TaskNavigationEnv,TaskNavigationActorCritic
    from .task_completion import SCHEMA as COMPLETION_SCHEMA,TaskCompletionEnv,TaskCompletionActorCritic
    if task.get('schema')==COMPLETION_SCHEMA:
        if not all(k in task for k in ('region_tasks','execution_feedback','task_navigation','task_completion')):
            raise ValueError('task completion v5 requires navigation, feedback and completion config')
        return TaskCompletionEnv,TaskCompletionActorCritic
    if 'task_completion' in task:raise ValueError('task completion requires the explicit v5 schema')
    if task.get('schema')==NAVIGATION_SCHEMA:
        if not all(key in task for key in ('region_tasks','execution_feedback','task_navigation')):
            raise ValueError('task navigation v4 requires task, phase and feedback config')
        return TaskNavigationEnv,TaskNavigationActorCritic
    if 'task_navigation' in task:
        raise ValueError('task navigation requires the explicit v4 policy schema')
    if task.get('task_potential') is not None and task.get('schema')!=OUTCOME_SCHEMA:
        raise ValueError('task potential requires the explicit v3 policy schema')
    if task.get('view_retry') is not None and task.get('schema')!=OUTCOME_SCHEMA:
        raise ValueError('view retry requires the explicit v3 policy schema')
    if 'exploration_reward' in task and task.get('schema')!=OUTCOME_SCHEMA:
        raise ValueError('measured progress reward requires the explicit v3 policy schema')
    if task.get('schema')==OUTCOME_SCHEMA:
        from .outcome_env import OutcomeCandidateEnv
        if 'region_tasks' not in task or 'execution_feedback' not in task:
            raise ValueError('outcome v3 requires regional tasks and explicit feedback config')
        return OutcomeCandidateEnv,OutcomeActorCritic
    if 'execution_feedback' in task:
        raise ValueError('execution feedback requires the explicit v3 policy schema')
    if 'region_tasks' in task:
        from .region_env import RegionCandidateEnv
        from .region_policy import RegionActorCritic
        return RegionCandidateEnv,RegionActorCritic
    from .candidate_env import CandidateEnv
    return CandidateEnv,CandidateActorCritic


def parameter_digest(model):
    digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def run_candidate_ppo(probe,cfg,task,mapper,capture,report,limits,output):
    from .candidate_env import CandidateEnv
    settings=task['candidate_ppo'];torch.manual_seed(settings['seed']);np.random.seed(settings['seed'])
    torch.set_num_threads(2);device=settings['device']
    for key in ('total_steps','rollout_steps','episode_steps','epochs','minibatch_size','eval_steps'):
        if not isinstance(settings[key],int) or settings[key]<1:raise ValueError(f'invalid {key}')
    if settings['rollout_steps']<2:raise ValueError('PPO requires at least two rollout samples')
    started=time.perf_counter()
    env_class,model_class=candidate_components(task)
    env=env_class(probe,task,mapper,capture,limits,camera=cfg['camera'],
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=report)
    model=model_class().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    interface=dict(camera=cfg['camera'],planning=task['planning'],execution=task['execution'],
        candidate_proposal=task['mission'].get('active_observation'),execution_feedback=task.get('execution_feedback'),
        view_retry=task.get('view_retry'),exploration_reward=task.get('exploration_reward'),
        map_classification=task.get('map',{}).get('classification'))
    if task.get('task_potential') is not None:interface['task_potential']=task['task_potential']
    if task.get('task_navigation') is not None:interface['task_navigation']=task['task_navigation']
    if task.get('task_completion') is not None:interface['task_completion']=task['task_completion']
    report['initial_model_sha256']=parameter_digest(model)
    save_checkpoint(output/'initial_policy.pt',model,optimizer,settings,0,task.get('region_tasks'),interface)
    report.update(policy=model.policy_schema,ppo_connected=True,training_updates=[],
        pass_scope='short single-drone training pipeline and measured safety, not learned exploration or swarm success',
        exploration_success_demonstrated=False)
    all_samples=[];rollout=[];observation=env.observe()
    for step in range(settings['total_steps']):
        with torch.no_grad():
            dist,value=model(stack_observations([observation],device));action=dist.sample();logp=dist.log_prob(action)
        nxt,reward,terminal,timeout,info=env.step(int(action.item()),observation.batch.batch_id)
        with torch.no_grad():next_value=0. if terminal else float(model(stack_observations([nxt],device))[1].item())
        sample=dict(observation=observation,action=int(action),logp=float(logp),value=float(value),next_value=next_value,
            reward=reward,terminated=terminal,truncated=timeout,elapsed=info['elapsed_s'],policy_version=len(report['training_updates']))
        rollout.append(sample);all_samples.append(sample)
        print(f'CANDIDATE_PPO phase=train step={step+1} action={info["requested"]}:{int(action)} new={info["new_sensor_voxels"]} reward={reward:.4f} stop={info["failure"]}',flush=True)
        if len(rollout)>=settings['rollout_steps'] or step+1==settings['total_steps']:
            fields=['action','logp','value','next_value','reward','terminated','truncated','elapsed']
            update=update_ppo(model,optimizer,[s['observation'] for s in rollout],*[ [s[k] for s in rollout] for k in fields],settings)
            update['train_step']=step+1;report['training_updates'].append(update)
            print('CANDIDATE_PPO_UPDATE='+json.dumps(update),flush=True);rollout=[]
        if step+1<settings['total_steps']:
            if terminal or timeout:env.reset();observation=env.observe()
            else:observation=nxt
    checkpoint=output/'candidate_policy.pt';save_checkpoint(checkpoint,model,optimizer,settings,len(all_samples),task.get('region_tasks'),interface)
    frozen=all_samples[-1]['observation']
    loaded,metadata=load_checkpoint(checkpoint,device,expected_schema=model.policy_schema)
    with torch.no_grad():
        before=model(stack_observations([frozen],device));after=loaded(stack_observations([frozen],device))
        reload_error=max(float((before[0].probs-after[0].probs).abs().max()),float((before[1]-after[1]).abs().max()))
    arrays={k:np.stack([s['observation'].tensors[k] for s in all_samples]) for k in all_samples[0]['observation'].tensors}
    arrays.update({k:np.array([s[k] for s in all_samples]) for k in ('action','logp','value','next_value','reward','terminated','truncated','elapsed','policy_version')})
    arrays.update(batch_id=np.array([s['observation'].batch.batch_id for s in all_samples]),
                  episode_id=np.array([s['observation'].batch.episode_id for s in all_samples]))
    if 'region_tasks' in task:
        train_transitions=[t for t in report['transitions'] if t['phase']=='train']
        arrays.update(assignment_version=np.array([t['assignment_version'] for t in train_transitions]),
            assigned_new_sensor_voxels=np.array([t['assigned_new_sensor_voxels'] for t in train_transitions]))
    np.savez_compressed(output/'training_rollout.npz',**arrays)
    # Fresh simulator/map episode; no optimizer calls during checkpoint evaluation.
    if not env.done:report['episodes'][-1].update(end_time_s=env.now,collector_budget_ended=True)
    env.phase='eval';env.reset();observation=env.observe();loaded.eval()
    eval_observations=[];eval_actions=[];evaluation_parameter_digest=parameter_digest(loaded)
    for step in range(settings['eval_steps']):
        with torch.no_grad():dist,_=loaded(stack_observations([observation],device));action=int(dist.probs.argmax(-1).item())
        eval_observations.append(observation);eval_actions.append(action)
        nxt,reward,terminal,timeout,info=env.step(action,observation.batch.batch_id)
        print(f'CANDIDATE_PPO phase=eval step={step+1} action={info["requested"]}:{action} new={info["new_sensor_voxels"]} reward={reward:.4f} stop={info["failure"]}',flush=True)
        if terminal or timeout:break
        observation=nxt
    if not env.done:report['episodes'][-1].update(end_time_s=env.now,collector_budget_ended=True)
    eval_arrays={k:np.stack([o.tensors[k] for o in eval_observations]) for k in eval_observations[0].tensors}
    eval_arrays.update(action=np.array(eval_actions),batch_id=np.array([o.batch.batch_id for o in eval_observations]),
        episode_id=np.array([o.batch.episode_id for o in eval_observations]))
    np.savez_compressed(output/'evaluation_rollout.npz',**eval_arrays)
    report['checks']['evaluation_weights_unchanged']=parameter_digest(loaded)==evaluation_parameter_digest
    train=[t for t in report['transitions'] if t['phase']=='train'];evaluation=[t for t in report['transitions'] if t['phase']=='eval']
    novelty_from_frames=sum(f['fusion']['new_sensor_voxels'] for f in report['frames'])-sum(e['initial_sensor_novelty_excluded'] for e in report['episodes'])
    report['training_summary']=dict(train_steps=len(train),eval_steps=len(evaluation),updates=len(report['training_updates']),
        checkpoint=str(checkpoint),checkpoint_reload_max_error=reload_error,wall_s=time.perf_counter()-started,
        training_return=sum(t['reward'] for t in train),evaluation_return=sum(t['reward'] for t in evaluation),
        completed_goals=sum(t['completed_goals'] for t in report['transitions']),
        rewarded_new_sensor_voxels=sum(t['new_sensor_voxels'] for t in report['transitions']),
        predicted_gain_used_as_reward=False,critic_uses_scene_truth=False,evaluation_uses_loaded_checkpoint=True)
    report['checks'].update(train_budget_complete=len(train)==settings['total_steps'],
        eval_budget_complete=len(evaluation)==settings['eval_steps'] or bool(evaluation[-1].get('successful')),checkpoint_reload=reload_error<=1e-7,
        optimizer_updated_actor=all(u['actor_head_delta_l2']>0 for u in report['training_updates']),
        on_policy_probabilities=all(u['behavior_logprob_max_error']<=2e-5 for u in report['training_updates']),
        exact_frozen_action_masks=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
        no_heuristic_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']),
        fixed_one_second_decisions=all(t['terminated'] or math.isclose(t['elapsed_s'],1.,abs_tol=1e-7) for t in report['transitions']),
        actual_fusion_reward_accounting=novelty_from_frames==sum(t['new_sensor_voxels'] for t in report['transitions']),
        fresh_evaluation_epoch=report['episodes'][-1]['episode_id'] not in {s['observation'].batch.episode_id for s in all_samples})
    if 'region_tasks' in task:
        report['training_summary'].update(regional_reward=True,team_ledger_scope='single_drone_only',
            assistance_verified=False,completion_bonus_enabled='task_completion' in task,
            assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in report['transitions']))
        report['checks'].update(region_accounting=all(0<=t['assigned_new_sensor_voxels']<=t['new_sensor_voxels'] for t in report['transitions']),
            outside_task_candidates_retained=any(o['outside_task_candidate_count']>0 for o in report['region_observations']),
            regional_information_observed=any(t['assigned_new_sensor_voxels']>0 for t in report['transitions']))
    _audit_physics(report,cfg,task,limits,probe)
    report['passed']=bool(all(report['checks'].values()))
