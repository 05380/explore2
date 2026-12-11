#!/usr/bin/env python3
"""Audit bounded single-process candidate PPO: native maps, actions, rewards and policy versions.

Diagnostic v2 archives pre-reset successor tensors and identities. Replay all
values with the behavior checkpoint; v1 remains explicitly marked as lacking
independent timeout tensor evidence.
"""
import argparse,copy,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest
from racer_rmappo.rollout_evidence import tensor_digests
from audit_isaac_depth_evidence import audit as audit_depth
from audit_execution_feedback import audit as audit_feedback
from audit_candidate_ppo_run import audit as audit_samples
from audit_task_navigation import audit as audit_navigation


OBSERVATION_KEYS = ('ego','candidates','map_patch','task_map','present','action_mask')


def audit_control_barriers(root,worlds):
    """Count real control/substep evidence; reject padding and hidden failures."""
    checks={};dt=root['config']['sim']['physics_dt'];substeps=root['config']['control']['physics_steps_per_action']
    dt_control=dt*substeps
    total_rows=None
    for i,r in enumerate(worlds):
        ts=r['transitions'];trace=r['trace'];prefix=f'world_{i}_'
        checks[prefix+'all_world_times_match']=len(ts)==len(worlds[0]['transitions']) and all(
            math.isclose(t[k],v[k],abs_tol=1e-7) for t,v in zip(ts,worlds[0]['transitions'])
            for k in ('start_time_s','end_time_s','elapsed_s'))
        valid=True;count=0;rejections=True
        for t in ts:
            rows=[s for s in trace if s['episode_id']==t['episode_id'] and t['start_time_s']<s['time_s']<=t['end_time_s']+1e-8]
            count+=len(rows);duration=t['elapsed_s']
            valid &= (0<=duration<=1.+1e-7 and math.isclose(duration,len(rows)*dt_control,abs_tol=1e-7) and
                math.isclose(t['end_time_s']-t['start_time_s'],duration,abs_tol=1e-7) and
                (duration>=1.-1e-7 or t['terminated'] or t['truncated']))
            for j,row in enumerate(rows):
                valid &= (len(row['substeps'])==substeps and math.isclose(row['time_s'],t['start_time_s']+(j+1)*dt_control,abs_tol=1e-7))
                valid &= all(math.isclose(s['time_s'],t['start_time_s']+(j*substeps+k+1)*dt,abs_tol=1e-7) for k,s in enumerate(row['substeps']))
            if t['terminated'] and not t['successful']:
                rejections &= (t['failure']=='NO_SAFE_BRAKE' and not t['truncated'] and t['reward_components']['terminal_failure']==-10. and
                    any(p['kind']=='BRAKE' and p.get('episode_id')==t['episode_id'] and p.get('rejected_at_time_s')==t['end_time_s'] and
                        p.get('trajectory') is None and p.get('certificate',{}).get('passed') is False and
                        (p.get('reason')!='DIAGNOSTIC_INJECTION' or root.get('diagnostic_rejection_controls') is not None) for p in r['plans']))
        checks[prefix+'durations_from_real_ticks']=bool(valid and count==len(trace))
        checks[prefix+'planning_failures_explicit']=bool(rejections)
        checks[prefix+'physical_gate_preserved']=all(v for k,v in r['checks'].items() if k!='no_safety_abort')
        checks[prefix+'finite_collision_bounds']=all(s['finite'] and not s['collision'] and not s['out_of_bounds'] for s in trace)
        if total_rows is None:total_rows=len(trace)
        checks[prefix+'same_control_count']=len(trace)==total_rows
    timing=root['metrics']['physics_timing']
    checks['no_unaccounted_physics']=timing['physics_steps']==total_rows*substeps+timing['reset_sync_physics_steps']
    checks['reset_sync_exact']=timing['reset_sync_physics_steps']==root['reset_count']*substeps
    return dict(passed=all(checks.values()),checks=checks)


def audit_plan_flight_bounds(report,expected_protocol=None):
    """Independent control-hull and executed-reference checks, no planner call."""
    lo=np.asarray(report['config']['scene']['flight_bounds_min_m']);hi=np.asarray(report['config']['scene']['flight_bounds_max_m'])
    ok=True;count=0
    protocol=report.get('flight_bound_protocol','control_hull_v1')
    if expected_protocol is not None:ok &= protocol==expected_protocol
    if protocol=='tracking_tube_v2':
        margin=report['task_config']['planning']['tracking_margin_m']
        if not math.isfinite(margin) or margin<0:return dict(passed=False,reason='INVALID_TRACKING_MARGIN')
        physical_lo,physical_hi=lo.copy(),hi.copy();lo=lo+margin;hi=hi-margin
        recorded=report.get('reference_flight_bounds',{})
        ok &= bool(np.all(lo<hi) and np.array_equal(recorded.get('lower_m'),lo) and
            np.array_equal(recorded.get('upper_m'),hi) and recorded.get('tracking_margin_m')==margin and
            np.array_equal(recorded.get('physical_lower_m'),physical_lo) and np.array_equal(recorded.get('physical_upper_m'),physical_hi))
        # Successor records contain tensor digests and batch identity, not poses;
        # their tensors are independently replayed by audit_successors below.
        for decision in report.get('decisions',[]):
            for pose in decision['batch']['slots']:
                if pose is None:continue
                position=np.asarray(pose['position_m'])
                ok &= bool(position.shape==(3,) and np.isfinite(position).all() and np.all(position>=lo-1e-9) and np.all(position<=hi+1e-9))
    elif protocol!='control_hull_v1':ok=False
    for plan in report['plans']:
        t=plan.get('trajectory')
        if t is None:continue
        q=np.asarray(t['position_controls']);cert=plan.get('certificate',{}).get('flight_bounds',{})
        count+=1
        ok &= bool(q.ndim==2 and q.shape[1]==3 and np.isfinite(q).all() and
            np.all(q>=lo-1e-9) and np.all(q<=hi+1e-9) and cert.get('passed') and
            cert.get('reason')=='FLIGHT_BOUNDS_CONTROL_HULL' and np.array_equal(cert.get('lower_m'),lo) and np.array_equal(cert.get('upper_m'),hi))
    for row in report['trace']:
        q=np.asarray(row['reference_position_m']);ok &= bool(np.isfinite(q).all() and np.all(q>=lo-1e-9) and np.all(q<=hi+1e-9))
    return dict(passed=bool(ok and count),planned_trajectories=count)


def audit_successors(data, indices, model, decisions):
    """Replay the ending state's value with the collecting policy, never reset data."""
    indices=list(indices);checks={'world_report_count':len(data)==len(decisions) and bool(data)};max_error=0.;timeout_count=0
    for world,(d,records) in enumerate(zip(data,decisions)):
        required={'next_'+k for k in OBSERVATION_KEYS} | {
            'observation_time_s','map_revision','next_observation_time_s','next_map_revision',
            'next_episode_id','next_batch_id'}
        prefix=f'world_{world}_'
        checks[prefix+'successor_fields']=required <= set(d)
        if not checks[prefix+'successor_fields']:continue
        lookup={x['batch']['batch_id']:x for x in records}
        identities=True;continuity=True;finite=True;fingerprints=True;terminals=True;valid_indices=[]
        for j in indices:
            if d['terminated'][j]:
                terminals &= ('next_observation_valid' in d and not d['next_observation_valid'][j] and not d['truncated'][j] and
                    float(d['next_value'][j])==0. and d['next_batch_id'][j]=='' and d['next_episode_id'][j]=='' and
                    int(d['next_map_revision'][j])==-1 and all(not np.any(d['next_'+k][j]) for k in OBSERVATION_KEYS))
                continue
            valid_indices.append(j)
            if 'next_observation_valid' in d:identities &= bool(d['next_observation_valid'][j])
            old=lookup.get(str(d['batch_id'][j]));nxt=lookup.get(str(d['next_batch_id'][j]))
            identities &= (not bool(d['terminated'][j]) and
                d['next_episode_id'][j]==d['episode_id'][j] and
                int(d['next_map_revision'][j])>=int(d['map_revision'][j]) and
                math.isclose(float(d['next_observation_time_s'][j]-d['observation_time_s'][j]),float(d['elapsed'][j]),abs_tol=1e-7,rel_tol=0))
            for record,episode,batch_time,revision in (
                (old,d['episode_id'][j],d['observation_time_s'][j],d['map_revision'][j]),
                (nxt,d['next_episode_id'][j],d['next_observation_time_s'][j],d['next_map_revision'][j])):
                identities &= (record is not None and record['episode_id']==episode and
                    record['batch']['episode_id']==episode and record['batch']['map_revision']==revision and
                    math.isclose(record['time_s'],float(batch_time),abs_tol=1e-7,rel_tol=0))
            finite &= all(np.isfinite(d['next_'+k][j]).all() for k in OBSERVATION_KEYS)
            fingerprints &= (nxt is not None and nxt.get('source_batch_id')==d['batch_id'][j] and
                nxt.get('tensor_sha256')==tensor_digests({k:d['next_'+k][j] for k in OBSERVATION_KEYS}))
            if not d['truncated'][j] and j+1<len(d['action']):
                continuity &= (d['next_batch_id'][j]==d['batch_id'][j+1] and
                    all(np.array_equal(d['next_'+k][j],d[k][j+1]) for k in OBSERVATION_KEYS))
            if d['truncated'][j]:
                timeout_count+=1
                if j+1<len(d['action']):
                    identities &= d['next_episode_id'][j]!=d['episode_id'][j+1]
        checks[prefix+'terminal_never_bootstraps']=bool(terminals)
        checks[prefix+'successor_identity_and_time']=bool(identities)
        checks[prefix+'ordinary_successor_tensors_exact']=bool(continuity)
        checks[prefix+'successor_tensors_finite']=bool(finite)
        checks[prefix+'successor_collection_fingerprints']=bool(fingerprints)
        if not finite or not valid_indices:continue
        inputs={k:torch.as_tensor(d['next_'+k][valid_indices]) for k in OBSERVATION_KEYS}
        with torch.no_grad():_,values=model(inputs)
        predicted=values.cpu().numpy();saved=d['next_value'][valid_indices]
        error=float(np.max(np.abs(predicted-saved)))
        checks[prefix+'all_successor_values']=bool(np.isfinite(error) and error<=2e-5)
        max_error=max(max_error,error) if np.isfinite(error) else float('inf')
    return dict(passed=all(checks.values()),checks=checks,timeout_samples=timeout_count,
        next_value_max_error=max_error if math.isfinite(max_error) else None)


def audit(directory,source_root):
    r=json.loads((directory/'report.json').read_text());checks=dict(runtime_passed=r['passed']);results=[]
    execution=json.loads((directory/'execution.json').read_text())
    checks['clean_native_exit']=execution['exit_code']==0 and execution['native_shutdown_returned']
    checks['runtime_sources_exact']=all(hashlib.sha256((source_root/f).read_bytes()).hexdigest()==h for f,h in r['source_sha256'].items())
    n=r['num_envs'];length=r['steps_per_update_per_world'];data=[];decisions=[]
    has_successors=r.get('successor_evidence_version') in ('pre_reset_successor_v1','terminal_aware_pre_reset_v2')
    if r['schema'] in ('single_kit_candidate_ppo_diagnostic_v2','single_kit_candidate_ppo_pilot_v3'):checks['successor_contract']=has_successors
    successor_results=[];world_reports=[]
    for i in range(n):
        d=directory/f'env_{i}';report=json.loads((d/'report.json').read_text())
        world_reports.append(report)
        decisions.append(report['decisions']+report.get('successor_observations',[]))
        checks[f'env_{i}_depth']=audit_depth(d)==0
        checks[f'env_{i}_feedback']=audit_feedback(d)==0
        samples=audit_samples(d);(d/'independent_audit.json').write_text(json.dumps(samples,indent=2)+'\n')
        checks[f'env_{i}_samples_and_rewards']=samples['passed']
        checks[f'env_{i}_navigation']=audit_navigation(d)['passed']
        if r.get('flight_bound_protocol') in ('control_hull_v1','tracking_tube_v2'):
            checks[f'env_{i}_flight_bounds']=audit_plan_flight_bounds(report,r['flight_bound_protocol'])['passed']
        with np.load(d/'training_rollout.npz') as saved:data.append({k:saved[k] for k in saved.files})
        results.append(dict(env_id=i,steps=len(data[-1]['action']),metrics=report['metrics'],
            assigned_new_sensor_voxels=int(data[-1]['assigned_new_sensor_voxels'].sum()),
            planner_rejections=sum(t['planner_failed'] for t in report['transitions']),
            safety_overrides=sum(t['safety_overrides'] for t in report['transitions'])))
    distribution=r.get('training_distribution',{})
    if distribution.get('version')=='cardinal_regions_seeded_outdoor_v1':
        expected=distribution.get('worlds',[])
        checks['diverse_world_distribution_declared']=bool(distribution.get('passed') and len(expected)==n
            and distribution.get('distinct_layout_seeds') and distribution.get('distinct_regions')
            and distribution.get('policy_inputs_exclude_scene_truth') and distribution.get('reward_unchanged'))
        checks['diverse_world_runtime_geometry_exact']=bool(
            r['config']['scene'].get('world_obstacles')==[row['obstacles'] for row in expected]
            and all(report['config']['scene']['obstacles']==row['obstacles']
                and report.get('training_distribution_world')==row for report,row in zip(world_reports,expected)))
        checks['diverse_world_responsibilities_exact']=bool(all(
            report['task_config']['region_tasks']['training_region_cycle']==[row['region_name']]
            and report['task_config']['region_tasks']['evaluation_region']==row['region_name']
            and report['episodes'] and all(ep['initial_task_region']==row['region_name'] for ep in report['episodes'])
            for report,row in zip(world_reports,expected)))
    barrier_audit=None
    if r.get('control_barrier_protocol')=='joint_control_boundary_v1':
        barrier_audit=audit_control_barriers(r,world_reports);checks['control_barrier_evidence']=barrier_audit['passed']
    torch.set_num_threads(2);policy_checks=[]
    for version,update in enumerate(r['updates']):
        model,meta=load_checkpoint(directory/f'checkpoint_{version}.pt',expected_schema=r['task_config']['schema']);model.train()
        after,_=load_checkpoint(directory/f'checkpoint_{version+1}.pt',expected_schema=r['task_config']['schema'])
        if version==0:checks['initial_parameters_exact']=parameter_digest(model)==r['initial_parameter_sha256']
        indices=range(version*length,(version+1)*length)
        fields={k:np.stack([d[k][j] for j in indices for d in data]) for k in data[0]}
        inputs={k:torch.as_tensor(fields[k]) for k in ('ego','candidates','map_patch','task_map','present','action_mask')}
        with torch.no_grad():dist,value=model(inputs)
        error=float(np.max(np.abs(dist.log_prob(torch.as_tensor(fields['action'])).numpy()-fields['old_logp'])))
        value_error=float(np.max(np.abs(value.numpy()-fields['value'])))
        expected_old_steps=r.get('initial_train_steps',0)+version*n*length
        checks[f'policy_{version}_step_count']=meta['train_steps']==expected_old_steps
        checks[f'policy_{version}_old_probabilities']=error<=2e-5
        checks[f'policy_{version}_old_values']=value_error<=2e-5
        checks[f'policy_{version}_stored_version']=np.all(fields['policy_version']==version)
        head=lambda m:{k:v for k,v in m.state_dict().items() if k.startswith(('pose_logit','special_logits'))}
        before_params,after_params=head(model),head(after)
        delta=sum(float((after_params[k]-v).square().sum()) for k,v in before_params.items())**.5
        checks[f'policy_{version}_actor_delta']=delta>0 and math.isclose(delta,update['actor_head_delta_l2'],abs_tol=1e-8)
        # Within each rollout, next observations at ordinary transitions are the
        # next saved rows of THIS world and SAME policy, never the next world.
        max_next_error=0.
        for d in data:
            for j in range(version*length,(version+1)*length-1):
                if d['terminated'][j] or d['truncated'][j]:continue
                inp={k:torch.as_tensor(d[k][j+1:j+2]) for k in inputs}
                with torch.no_grad():_,next_value=model(inp)
                max_next_error=max(max_next_error,abs(float(next_value[0])-float(d['next_value'][j])))
        checks[f'policy_{version}_ordinary_successor_values']=max_next_error<=2e-5
        if has_successors:
            successor=audit_successors(data,indices,model,decisions);successor_results.append(successor)
            checks[f'policy_{version}_all_pre_reset_successors']=successor['passed']
        policy_checks.append(dict(version=version,samples=len(fields['action']),old_logprob_max_error=error,
            old_value_max_error=value_error,ordinary_next_value_max_error=max_next_error,actual_actor_head_delta_l2=delta))
    transfer=r.get('interface_transfer')
    if transfer is None and r.get('learning_origin',{}).get('kind')=='reviewed_map_completion_interface_transfer_v1':
        transfer=r['learning_origin']
    if transfer is not None:
        first=torch.load(directory/'checkpoint_0.pt',map_location='cpu',weights_only=True)
        final=torch.load(directory/f"checkpoint_{len(r['updates'])}.pt",map_location='cpu',weights_only=True)
        checks['interface_transfer_kind']=transfer.get('kind')=='reviewed_map_completion_interface_transfer_v1'
        checks['interface_transfer_counter_and_resume_exact']=bool(
            transfer.get('adaptation_steps_start_at_zero')
            and first['train_steps']==r.get('initial_train_steps')
            and (
                ('interface_transfer' in r and r.get('initial_train_steps')==0)
                or ('resume' in r and r['resume'].get('parent_train_steps')==first['train_steps'])
            )
        )
        checks['interface_transfer_lineage_in_all_checkpoints']=bool(
            first.get('learning_origin')==transfer and final.get('learning_origin')==transfer)
        checks['interface_transfer_source_hash_exact']=hashlib.sha256(
            Path(transfer['source_checkpoint']).read_bytes()).hexdigest()==transfer['source_checkpoint_sha256']
        checks['interface_transfer_resets_optimizer_and_rng']=bool(
            not transfer['optimizer_restored'] and not transfer['rng_restored']
            and transfer['adaptation_steps_start_at_zero'])
        interface=final.get('interface_config',{})
        checks['new_map_completion_contract_recorded']=bool(
            interface.get('map_classification',{}).get('version')=='margin_hysteresis_v1'
            and interface.get('task_completion',{}).get('version')=='observed_task_completion_v2')
    rate_fork=r.get('learning_rate_fork')
    if rate_fork is not None:
        parent_path=Path(rate_fork['parent_checkpoint']);review_path=Path(rate_fork['review'])
        parent=torch.load(parent_path,map_location='cpu',weights_only=True)
        first=torch.load(directory/'checkpoint_0.pt',map_location='cpu',weights_only=True)
        review=json.loads(review_path.read_text());decision=review.get('decision',{})
        checks['learning_rate_fork_review_exact']=bool(
            rate_fork.get('kind')=='reviewed_learning_rate_fork_v1'
            and hashlib.sha256(parent_path.read_bytes()).hexdigest()==rate_fork['parent_checkpoint_sha256']
            and hashlib.sha256(review_path.read_bytes()).hexdigest()==rate_fork['review_sha256']
            and review.get('schema')=='bounded_interface_adaptation_review_v1' and review.get('passed')
            and decision.get('keep_checkpoint_1_as_working_baseline') and not decision.get('promote_checkpoint_3'))
        previous=parent['native_vector_state']['contract'];current=first['native_vector_state']['contract']
        def without_rate(value):
            value=copy.deepcopy(value);value['task_config']['candidate_ppo'].pop('learning_rate',None);return value
        checks['learning_rate_fork_only_contract_change']=bool(
            without_rate(previous)==without_rate(current)
            and previous['task_config']['candidate_ppo']['learning_rate']==rate_fork['previous_learning_rate']
            and current['task_config']['candidate_ppo']['learning_rate']==rate_fork['new_learning_rate']
            and 0<rate_fork['new_learning_rate']<rate_fork['previous_learning_rate'])
        old_opt=parent['optimizer'];new_opt=first['optimizer']
        state_exact=(old_opt['state'].keys()==new_opt['state'].keys() and all(
            old_opt['state'][key].keys()==new_opt['state'][key].keys() and all(
                torch.equal(value,new_opt['state'][key][name]) if torch.is_tensor(value) else value==new_opt['state'][key][name]
                for name,value in old_opt['state'][key].items()) for key in old_opt['state']))
        def groups_without_rate(groups):
            groups=copy.deepcopy(groups)
            for group in groups:group.pop('lr',None)
            return groups
        checks['learning_rate_fork_optimizer_exact_except_rate']=bool(
            state_exact and groups_without_rate(old_opt['param_groups'])==groups_without_rate(new_opt['param_groups'])
            and all(group['lr']==rate_fork['new_learning_rate'] for group in new_opt['param_groups']))
        old_rng=parent['native_vector_state']['rng'];new_rng=first['native_vector_state']['rng']
        checks['learning_rate_fork_rng_exact']=bool(
            torch.equal(old_rng['torch_cpu'],new_rng['torch_cpu'])
            and old_rng['numpy_name']==new_rng['numpy_name']
            and torch.equal(old_rng['numpy_keys'],new_rng['numpy_keys'])
            and old_rng['numpy_pos']==new_rng['numpy_pos']
            and old_rng['numpy_has_gauss']==new_rng['numpy_has_gauss']
            and old_rng['numpy_cached_gauss']==new_rng['numpy_cached_gauss']
            and old_rng['python']==new_rng['python'])
    distribution_transfer=r.get('distribution_transfer')
    if distribution_transfer is not None:
        parent_path=Path(distribution_transfer['source_checkpoint']);selection_path=Path(distribution_transfer['selection'])
        parent=torch.load(parent_path,map_location='cpu',weights_only=True)
        first=torch.load(directory/'checkpoint_0.pt',map_location='cpu',weights_only=True)
        final=torch.load(directory/f"checkpoint_{len(r['updates'])}.pt",map_location='cpu',weights_only=True)
        selection=json.loads(selection_path.read_text())
        parent_model,_=load_checkpoint(parent_path,expected_schema=r['task_config']['schema'])
        initial_model,_=load_checkpoint(directory/'checkpoint_0.pt',expected_schema=r['task_config']['schema'])
        checks['distribution_transfer_review_exact']=bool(
            distribution_transfer.get('kind')=='reviewed_training_distribution_transfer_v1'
            and selection.get('schema')=='current_exploration_working_checkpoint_v1' and selection.get('selected')
            and Path(selection.get('checkpoint','')).resolve()==parent_path.resolve()
            and hashlib.sha256(parent_path.read_bytes()).hexdigest()==distribution_transfer['source_checkpoint_sha256']==selection.get('checkpoint_sha256')
            and hashlib.sha256(selection_path.read_bytes()).hexdigest()==distribution_transfer['selection_sha256'])
        checks['distribution_transfer_weights_exact']=bool(
            distribution_transfer.get('weights_preserved')
            and parameter_digest(parent_model)==parameter_digest(initial_model)==distribution_transfer.get('initial_parameter_sha256'))
        checks['distribution_transfer_fresh_learning_state']=bool(
            not distribution_transfer.get('optimizer_restored') and not distribution_transfer.get('rng_restored')
            and distribution_transfer.get('adaptation_steps_start_at_zero') and r.get('initial_train_steps')==0
            and first['train_steps']==0 and not first['optimizer']['state'])
        checks['distribution_transfer_lineage_exact']=bool(
            first.get('learning_origin')==distribution_transfer==final.get('learning_origin')
            and first['native_vector_state']['contract'].get('environment_distribution')==distribution_transfer.get('environment_distribution')
            and distribution_transfer.get('source_train_steps')==parent.get('train_steps'))
    checks['distinct_world_action_sequences']=n==1 or any(not np.array_equal(data[0]['action'],d['action']) for d in data[1:])
    checks['world_epoch_ids_disjoint']=sum(len(set(d['episode_id'])) for d in data)==len(set(np.concatenate([d['episode_id'] for d in data])))
    if r.get('reset_mode')=='joint_on_any_episode_end':
        expected=[b['sample_step']-1 for b in r['reset_barriers']]
        checks['joint_endings_match_barriers']=all(np.flatnonzero(d['terminated']|d['truncated']).tolist()==expected for d in data)
        checks['joint_resets_change_epoch_only_at_barriers']=all(
            np.flatnonzero(d['episode_id'][1:]!=d['episode_id'][:-1]).tolist()==[j for j in expected if j+1<len(d['action'])] for d in data)
    else:
        checks['all_timeouts_real_episode_ends']=all(np.flatnonzero(d['truncated']).tolist()==[length*(i+1)-1 for i in range(len(r['updates']))] for d in data)
    result=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},scope=__doc__,worlds=results,policy_replay=policy_checks,
        total_samples=sum(len(d['action']) for d in data),native_ppo_updates=len(r['updates']),metrics=r['metrics'],
        successor_replay=successor_results,control_barrier_audit=barrier_audit,
        timeout_successor_tensor_replay=bool(has_successors and successor_results and all(x['passed'] for x in successor_results) and sum(x['timeout_samples'] for x in successor_results)==sum(int(d['truncated'].sum()) for d in data) and any(d['truncated'].any() for d in data)),
        asynchronous_reset_verified=False,learned_exploration_proven=False,
        report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (directory/'vector_ppo_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--source-root',type=Path,required=True);a=p.parse_args()
    r=audit(a.directory,a.source_root);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
