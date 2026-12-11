"""Rule baselines and optional training labels on the regional action interface.

Rules consume policy-visible features. Different actions produce different
maps; the generator and initial conditions, not all later batches, are shared.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from .candidate_policy import stack_observations
from .candidate_ppo import load_checkpoint, _audit_physics, candidate_components
from .exploration_planning import _reachable
from .region_env import RegionCandidateEnv
from .region_policy import RegionActorCritic, SCHEMA


def observation_digest(observation):
    digest=hashlib.sha256()
    for key,array in sorted(observation.tensors.items()):
        digest.update(key.encode());digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def select_region_rule(observation,cruise_speed=1.5,yaw_rate=1.):
    """Commit to a goal; score information, progress and support per time.

    (assigned hits + .2*all hits + 4*positive task progress in metres +
    2*normalized log support) / duration. Recent view repeats get factor .2.
    Predictions are only for selection, never measured reward.
    """
    if cruise_speed<=0 or yaw_rate<=0:raise ValueError('positive limits required')
    mask=observation.tensors['action_mask'];tokens=observation.tensors['candidates']
    if tokens.shape[1] not in (20,32):raise ValueError('regional v2/v3 observation required')
    if mask[-2]:return len(mask)-2,dict(reason='COMMIT_CURRENT_GOAL',ranking=[])
    ranked=[]
    for i in np.flatnonzero(mask[:-2]):
        t=tokens[i];pose=observation.batch.slots[i]
        gain=64*(float(t[17])+.2*float(t[6]));progress=8*max(float(t[16]),0.)
        duration=1+max(8*float(t[5])/cruise_speed,abs(math.atan2(float(t[3]),float(t[4])))/yaw_rate)
        recent=bool(t[8]>0 and t[13]<.5)
        score=(gain+4*progress+2*max(float(t[7]),0.))/duration*(.2 if recent else 1.)
        ranked.append(dict(index=int(i),candidate_id=pose.candidate_id,score=score,
            predicted_weighted_hits=gain,positive_task_progress_m=progress,
            duration_proxy_s=duration,recent_repeat_discount=recent))
    ranked.sort(key=lambda r:(-r['score'],r['candidate_id']))
    if ranked:return ranked[0]['index'],dict(reason='REGION_INFORMATION_TIME',ranking=ranked)
    if not mask[-1]:raise ValueError('no available action')
    return len(mask)-1,dict(reason='NO_VALID_POSE',ranking=[])



def select_region_feedback_rule(observation,cruise_speed=1.5,yaw_rate=1.):
    """Rule baseline/teacher: discount predictions using prior measured outcomes.

    Does not replace PPO actions, remove candidates, or consume scene truth.
    An untested or interrupted view keeps its original score. A completed
    view's discount combines measured information and resolved safety support;
    a positive floor permits revisits after other choices are exhausted.
    """
    from .execution_feedback import RESULT_FIELDS
    tokens=observation.tensors['candidates']
    if tokens.shape[1]!=20+len(RESULT_FIELDS):raise ValueError('measured feedback requires v3 observations')
    action,selection=select_region_rule(observation,cruise_speed,yaw_rate)
    if not selection['ranking']:return action,selection
    ranking=[]
    for original in selection['ranking']:
        row=dict(original);feedback=dict(zip(RESULT_FIELDS,tokens[row['index'],20:]))
        factor=1.
        if (feedback['has_result'] and not feedback['interrupted'] and
            any(feedback[k] for k in ('observed','no_valid_depth','no_map_update'))):
            information_ratio=500*max(0.,float(feedback['actual_new_voxels_over_500']))/max(row['predicted_weighted_hits'],1.)
            support_fraction=max(0.,float(feedback['resolved_free_support_fraction']))
            opened=float(feedback['log1p_new_connected_volume_m3'])>0
            factor=max(.05,min(1.,max(information_ratio,support_fraction,float(opened))))
        row.update(base_score=row['score'],measured_outcome_factor=factor,score=row['score']*factor)
        ranking.append(row)
    ranking.sort(key=lambda row:(-row['score'],row['candidate_id']))
    return ranking[0]['index'],dict(reason='MEASURED_FEEDBACK_INFORMATION_TIME',ranking=ranking)


def candidate_opportunities(observation,position,initial_position,lower,upper):
    tokens=observation.tensors['candidates'];present=observation.tensors['present']
    valid=observation.tensors['action_mask'][:-2];poses=observation.batch.slots
    outside=np.array([p is not None and bool(np.any((np.array(p.position_m)<lower)|
                       (np.array(p.position_m)>upper))) for p in poses])
    radius=np.array([math.dist(initial_position,p.position_m) if p else 0. for p in poses])
    advancing=present&(tokens[:,16]>1e-6)
    return dict(position_m=list(position),present_pose_count=int(present.sum()),valid_pose_count=int(valid.sum()),
        present_outside_launch_count=int((present&outside).sum()),valid_outside_launch_count=int((valid&outside).sum()),
        present_task_progress_count=int(advancing.sum()),valid_task_progress_count=int((valid&advancing).sum()),
        present_inside_task_count=int(np.sum(present&(tokens[:,14]>0))),
        valid_inside_task_count=int(np.sum(valid&(tokens[:,14]>0))),
        max_present_excursion_m=float(radius.max()),
        max_valid_task_progress_m=float(max(0.,np.max(tokens[valid,16])*8)) if valid.any() else 0.,
        source_counts=dict(Counter(p.source for p in poses if p is not None)))


def select_network_action(distribution,mode='greedy',generator=None):
    """Evaluation-only categorical draw, with an RNG isolated from simulator/model.

    A forced action still consumes one draw, making saved trajectories exactly
    replayable from the sampling seed. No temperature, mask, or policy changes.
    """
    if mode not in ('greedy','categorical') or distribution.probs.shape[0]!=1:
        raise ValueError('one decision and a supported evaluation mode required')
    probs=distribution.probs.detach().cpu()
    greedy=int(probs.argmax(-1).item())
    if mode=='categorical':
        if generator is None:raise ValueError('explicit evaluation RNG required')
        action=int(torch.multinomial(probs,1,generator=generator).item())
    else:action=greedy
    return action,dict(reason='GREEDY_NETWORK' if mode=='greedy' else 'SAMPLED_NETWORK',
        selected_probability=float(probs[0,action]),greedy_index=greedy,
        wait_probability=float(probs[0,-1]),pose_probability_mass=float(probs[0,:-2].sum()),
        entropy=float(distribution.entropy()[0]))


def run_region_benchmark(probe,cfg,task,mapper,capture,report,limits,output,*,policy_name,checkpoint_path=None):
    options=task['comparison'];steps=options['steps'];seed=options['seed']
    if policy_name not in ('rule','untrained','ppo'):raise ValueError('unknown selector')
    action_mode=options.get('network_action_mode','greedy')
    sampling_seed=options.get('action_sampling_seed',seed)
    if action_mode not in ('greedy','categorical') or type(sampling_seed) is not int or sampling_seed<0:
        raise ValueError('invalid evaluation action mode or sampling seed')
    if policy_name=='rule' and action_mode!='greedy':raise ValueError('sampling is only defined for network evaluation')
    action_generator=torch.Generator(device='cpu').manual_seed(sampling_seed)
    rule_variant=options.get('rule_selector','legacy_information_time')
    if rule_variant not in ('legacy_information_time','measured_feedback_v1','task_navigation_v1'):raise ValueError('unknown rule variant')
    rule_selector=select_region_feedback_rule if rule_variant=='measured_feedback_v1' else select_region_rule
    if rule_variant=='task_navigation_v1':
        from .task_navigation import select_task_navigation_rule
        rule_selector=select_task_navigation_rule
    if not isinstance(steps,int) or steps<1 or steps!=task['candidate_ppo']['episode_steps']:
        raise ValueError('comparison must match full episode budget')
    if task['region_tasks'].get('diagnostic_eval_transfer'):raise ValueError('no timed transfer in comparison')
    torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
    env_class,model_class=candidate_components(task)
    expected_schema=model_class().policy_schema
    torch.manual_seed(seed)
    started=time.perf_counter();metadata={};model=None
    if policy_name=='ppo':
        if checkpoint_path is None:raise ValueError('existing checkpoint required')
        checkpoint_path=Path(checkpoint_path)
        model,metadata=load_checkpoint(checkpoint_path,'cpu',expected_schema=expected_schema)
        report['comparison_checkpoint']=dict(path=str(checkpoint_path.resolve()),
            sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),train_steps=metadata['train_steps'])
    elif policy_name=='untrained':model=model_class()
    if model is not None:model.eval()
    before={k:p.detach().clone() for k,p in model.named_parameters()} if model else {}
    env=env_class(probe,task,mapper,capture,limits,camera=cfg['camera'],
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=report,phase='eval')
    report.update(policy='region_comparison_'+policy_name,ppo_connected=policy_name=='ppo',
        pass_scope='matched evaluation integrity and safety; not task completion or convergence',
        exploration_success_demonstrated=False,comparison_records=[])
    observation=env.observe();initial=env.state['position_m']
    lower=np.array(task['map']['surveyed_launch_min_m']);upper=np.array(task['map']['surveyed_launch_max_m'])
    digest=observation_digest(observation);observations=[];actions=[]
    with (output/'comparison_progress.jsonl').open('w') as stream:
        for step in range(steps):
            diagnostic=candidate_opportunities(observation,env.state['position_m'],initial,lower,upper)
            snapshot=mapper.snapshot();parents,_=_reachable(snapshot,env.safe,env.state['position_m'],**env.routing_kwargs)
            points=np.array([snapshot.spec.center(index) for index in parents]).reshape(-1,3)
            diagnostic.update(reachable_safe_cells=len(parents),
                reachable_outside_launch_cells=int(np.any((points<lower)|(points>upper),axis=1).sum()),
                reachable_max_excursion_m=float(np.linalg.norm(points-initial,axis=1).max()) if len(points) else 0.)
            if model is None:action,selection=rule_selector(observation,limits.cruise,limits.yaw_rate)
            else:
                with torch.no_grad():distribution,_=model(stack_observations([observation]))
                action,selection=select_network_action(distribution,action_mode,action_generator)
            observations.append(observation);actions.append(action)
            nxt,reward,terminal,truncated,info=env.step(action,observation.batch.batch_id)
            record=dict(step=step+1,diagnostic=diagnostic,selection=selection,transition=dict(info),
                final_position_m=env.state['position_m'],inside_task=env.grid.point_inside(env.state['position_m'],env.assignment))
            report['comparison_records'].append(record)
            stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush()
            print(f'REGION_COMPARE policy={policy_name} step={step+1}/{steps} action={info["requested"]} '
                  f'new={info["new_sensor_voxels"]} assigned={info["assigned_new_sensor_voxels"]} '
                  f'position={np.round(env.state["position_m"],2).tolist()} '
                  f'outside_candidates={diagnostic["present_outside_launch_count"]} stop={info["failure"]}',flush=True)
            if terminal or truncated:break
            observation=nxt
    arrays={k:np.stack([o.tensors[k] for o in observations]) for k in observations[0].tensors}
    arrays.update(action=np.array(actions),batch_id=np.array([o.batch.batch_id for o in observations]))
    np.savez_compressed(output/'comparison_observations.npz',**arrays)
    _audit_physics(report,cfg,task,limits,probe)
    records=report['comparison_records'];ts=report['transitions'];episode=report['episodes'][0]
    inside_times=[row['time_s'] for row in report['trace']
        if any(env.grid.point_inside(sub['position_m'],env.assignment) for sub in row['substeps'])]
    credited=sum(t['new_sensor_voxels'] for t in ts)
    report['checks'].update(full_budget=len(records)==steps or bool(ts[-1].get('successful')),
        no_parameter_changes=all(torch.equal(p,before[k]) for k,p in model.named_parameters()) if model else True,
        exact_action_masks=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
        fixed_one_second_decisions=all(t['terminated'] or math.isclose(t['elapsed_s'],1.,abs_tol=1e-7) for t in ts),
        single_fixed_assignment=len(report['assignments'])==1 and report['assignments'][0]['region_name']==task['region_tasks']['evaluation_region'],
        fusion_reward_accounting=credited==sum(f['fusion']['new_sensor_voxels'] for f in report['frames'])-episode['initial_sensor_novelty_excluded'],
        regional_accounting=all(0<=t['assigned_new_sensor_voxels']<=t['new_sensor_voxels'] for t in ts),
        all_eval_phase=all(t['phase']=='eval' for t in ts),
        no_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']))
    ds=[r['diagnostic'] for r in records]
    report['comparison_summary']=dict(policy=policy_name,seed=seed,region=task['region_tasks']['evaluation_region'],
        initial_observation_sha256=digest,checkpoint_train_steps=metadata.get('train_steps',0),
        rule_selector=rule_variant if model is None else None,network_action_mode=action_mode if model is not None else None,
        action_sampling_seed=sampling_seed if model is not None and action_mode=='categorical' else None,
        **{k:episode[k] for k in ('decisions','path_length_m','max_excursion_m','longest_outside_launch_s','completed_goals','return_sum')},
        new_sensor_voxels=credited,assigned_new_sensor_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),
        entered_task=bool(inside_times),first_task_entry_s=min(inside_times)-episode['start_time_s'] if inside_times else None,
        outside_candidate_decisions=sum(d['valid_outside_launch_count']>0 for d in ds),
        advancing_candidate_decisions=sum(d['valid_task_progress_count']>0 for d in ds),
        max_candidate_excursion_m=max(d['max_present_excursion_m'] for d in ds),
        max_reachable_excursion_m=max(d['reachable_max_excursion_m'] for d in ds),
        pose_decisions=sum(t['requested']=='POSE' for t in ts),wait_decisions=sum(t['requested']=='WAIT' for t in ts),
        planner_rejections=sum(t['planner_failed'] for t in ts),safety_overrides=sum(t['safety_overrides'] for t in ts),
        successful_count=sum(t.get('successful',False) for t in ts),
        terminal_count=sum(t['terminated'] for t in ts),wall_s=time.perf_counter()-started,
        outward_gate=episode['max_excursion_m']>=5. and episode['longest_outside_launch_s']>=10.,
        region_completion_verified=False,swarm_verified=False)
    report['passed']=bool(all(report['checks'].values()))
    (output/'comparison_summary.json').write_text(json.dumps(report['comparison_summary'],indent=2,allow_nan=False))
