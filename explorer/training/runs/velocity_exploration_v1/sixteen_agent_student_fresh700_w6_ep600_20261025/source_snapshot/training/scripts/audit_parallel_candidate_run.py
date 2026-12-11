#!/usr/bin/env python3
"""Reconstruct shared-policy rollout identities, behavior probabilities and GAE."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest


def decision_diagnostics(distribution, initial_distribution, masks, actions):
    """Separate target-choice uncertainty from masked execution/wait decisions."""
    masks=np.asarray(masks,dtype=bool);actions=np.asarray(actions)
    valid=masks.sum(1);multiple=masks[:,:-2].sum(1)>1
    forced_wait=(valid==1)&masks[:,-1]
    def mean(values, selected):
        return float(np.asarray(values)[selected].mean()) if selected.any() else None
    entropy=distribution.entropy().detach().cpu().numpy()
    initial_entropy=initial_distribution.entropy().detach().cpu().numpy()
    normalized=np.zeros(len(masks));initial_normalized=np.zeros(len(masks))
    choice=valid>1
    normalized[choice]=entropy[choice]/np.log(valid[choice])
    initial_normalized[choice]=initial_entropy[choice]/np.log(valid[choice])
    probs=distribution.probs.detach().cpu().numpy()
    return dict(samples=len(actions),pose_selections=int((actions<masks.shape[1]-2).sum()),
        continue_selections=int((actions==masks.shape[1]-2).sum()),
        wait_selections=int((actions==masks.shape[1]-1).sum()),
        target_choice_opportunities=int(multiple.sum()),forced_wait_steps=int(forced_wait.sum()),
        voluntary_wait_steps=int(((actions==masks.shape[1]-1)&~forced_wait).sum()),
        no_pose_available_steps=int((~masks[:,:-2].any(1)).sum()),
        behavior_entropy_all_steps=float(entropy.mean()),
        target_choice_entropy=mean(entropy,multiple),
        target_choice_normalized_entropy=mean(normalized,multiple),
        initial_policy_normalized_entropy_on_same_choices=mean(initial_normalized,multiple),
        target_choice_max_action_probability=mean(probs.max(1),multiple),
        target_choice_wait_probability=mean(probs[:,-1],multiple),
        interpretation='On-policy training diagnostics, not heldout performance or proof of convergence.')


def audit(directory,*,sensor_audits=False,partial=False,output=None):
    if partial and sensor_audits:raise ValueError('partial audit cannot certify unfinished native/sensor reports')
    torch.set_num_threads(2)
    source=directory/('run_status.json' if partial else 'summary.json')
    source_bytes=source.read_bytes();r=json.loads(source_bytes);checks={};errors=[];diagnostics=[]
    def check(name,value):
        checks[name]=bool(value)
        if not checks[name]:errors.append(name)
    if not partial:check('coordinator_complete',r['passed'] and r['status']=='complete')
    else:check('saved_prefix_available',len(r['updates'])>0)
    workers=r['collection']['workers'];expected=r['collection']['total_steps'];T=r['collection']['rollout_per_worker']
    native=[] if partial else [json.loads((directory/f'worker_{i}/report.json').read_text()) for i in range(workers)]
    initial,_=load_checkpoint(directory/'initial_policy.pt');initial.eval()
    initialization=r.get('weights_initialization')
    if initialization is not None:
        source_path=directory/'weights_init_policy.pt'
        source_model,_=load_checkpoint(source_path)
        _,initial_meta=load_checkpoint(directory/'initial_policy.pt')
        check('transfer:source_hash',hashlib.sha256(source_path.read_bytes()).hexdigest()==initialization['checkpoint_sha256'])
        check('transfer:exact_weights',parameter_digest(source_model)==parameter_digest(initial)==initialization['initial_parameter_sha256'])
        check('transfer:fresh_optimizer',initial_meta['optimizer']['state']=={})
        check('transfer:new_step_counter',initial_meta['train_steps']==r['initial_train_steps']==0)
        check('transfer:explicit_lineage',initial_meta.get('learning_origin')==initialization==r.get('learning_origin'))
        check('transfer:not_resume',r.get('resume') is None and not initialization['optimizer_restored'] and not initialization['torch_rng_restored'])
    by_worker=[[] for _ in range(workers)];count=0;all_ids=[];versions=[]
    # Only inspect the prefix published after checkpoint and rollout writes finish.
    # A later NPZ can be actively written; do not glob it during live training.
    paths=[directory/'rollouts'/f'update_{v:05d}.npz' for v in range(len(r['updates']))] if partial else sorted((directory/'rollouts').glob('update_*.npz'))
    for version,path in enumerate(paths):
        model,metadata=load_checkpoint(directory/'checkpoints'/f'policy_{version:05d}.pt');model.eval()
        check(f'v{version}:checkpoint_steps',metadata['train_steps']==r.get('initial_train_steps',0)+version*T*workers)
        with np.load(path) as d:
            keys=[k for k in d.files if 'bootstrap__'+k in d.files]
            tensors={k:torch.as_tensor(d[k]) for k in keys};bootstrap={k:torch.as_tensor(d['bootstrap__'+k]) for k in keys}
            with torch.no_grad():
                distribution,values=model(tensors);next_values=model(bootstrap)[1].numpy()
                logp=distribution.log_prob(torch.as_tensor(d['action'])).numpy()
                initial_distribution,_=initial(tensors)
            diagnostics.append(dict(policy_version=version,completed_steps=(version+1)*T*workers,
                **decision_diagnostics(distribution,initial_distribution,d['action_mask'],d['action'])))
            check(f'v{version}:finite_rollout',all(np.isfinite(d[k]).all() for k in keys+['logp','value','next_value','reward','advantage','returns','elapsed']))
            check(f'v{version}:no_safety_termination',not d['terminated'].any())
            next_values[d['terminated']]=0.
            check(f'v{version}:behavior_logp',np.max(np.abs(logp-d['logp']))<=2e-5)
            check(f'v{version}:behavior_values',np.allclose(values.numpy(),d['value'],rtol=0,atol=2e-5))
            check(f'v{version}:bootstrap_values',np.allclose(next_values,d['next_value'],rtol=0,atol=2e-5))
            check(f'v{version}:layout',tuple(d['trajectory_shape'])==(T,workers) and np.array_equal(d['worker_id'],np.tile(np.arange(workers),T)))
            check(f'v{version}:one_shared_policy',np.all(d['policy_version']==version))
            check(f'v{version}:valid_actions',all(d['action_mask'][i,a] for i,a in enumerate(d['action'])))
            guidance=r['settings'].get('rule_guidance')
            if guidance is not None:
                from racer_rmappo.rule_guidance import teacher_targets
                reconstructed=[]
                for i in range(len(d['action'])):
                    slots=[SimpleNamespace(candidate_id=str(c)) if c else None for c in d['candidate_ids'][i]]
                    reconstructed.append(SimpleNamespace(tensors={k:d[k][i] for k in keys},batch=SimpleNamespace(slots=slots)))
                labels=teacher_targets(reconstructed)
                check(f'v{version}:teacher_labels_replay',np.array_equal(labels,d['teacher_action']))
                elapsed_steps=r.get('initial_train_steps',0)+version*T*workers
                coefficient=float(guidance['initial_coefficient'])*max(0.,1.-elapsed_steps/guidance['decay_steps'])
                check(f'v{version}:teacher_weight_schedule',abs(float(d['guidance_coefficient'])-coefficient)<1e-12 and abs(r['updates'][version]['guidance_coefficient']-coefficient)<1e-12)
                selected=labels>=0
                if selected.any():
                    idx=np.flatnonzero(selected)
                    nll=float(-np.log(distribution.probs.numpy()[idx,labels[selected]]).mean())
                else:nll=0.
                check(f'v{version}:teacher_loss_record',abs(r['updates'][version]['teacher_nll_before']-nll)<2e-5 and r['updates'][version]['teacher_choice_count']==int(selected.sum()))
                check(f'v{version}:teacher_not_executed',not r['updates'][version]['teacher_actions_executed'])
            # Independent scalar recurrences; never call the runtime GAE helper.
            adv=np.zeros((T,workers),np.float64)
            settings=r['settings'];fields={k:d[k].reshape(T,workers) for k in ('reward','value','next_value','terminated','truncated','elapsed')}
            for worker in range(workers):
                tail=0.
                for t in reversed(range(T)):
                    discount=settings['gamma']**fields['elapsed'][t,worker]
                    delta=fields['reward'][t,worker]+discount*(not fields['terminated'][t,worker])*fields['next_value'][t,worker]-fields['value'][t,worker]
                    tail=delta+discount*settings['gae_lambda']**fields['elapsed'][t,worker]*(not (fields['terminated'][t,worker] or fields['truncated'][t,worker]))*tail
                    adv[t,worker]=tail
            check(f'v{version}:independent_gae',np.allclose(adv.ravel(),d['advantage'],rtol=1e-5,atol=2e-6))
            check(f'v{version}:independent_returns',np.allclose((adv+fields['value']).ravel(),d['returns'],rtol=1e-5,atol=2e-6))
            for i,w in enumerate(d['worker_id']) if not partial else ():
                by_worker[int(w)].append({k:np.array(d[k][i],copy=True) for k in [*keys,'action','policy_version','batch_id','episode_id','reward','terminated','truncated',*(['candidate_ids'] if guidance is not None else [])]})
            all_ids.extend(map(str,d['batch_id']));count+=len(d['action']);versions.append(version)
        after,after_metadata=load_checkpoint(directory/'checkpoints'/f'policy_{version+1:05d}.pt')
        if r['settings'].get('rule_guidance') is not None:
            with torch.no_grad():
                divergence=torch.distributions.kl_divergence(distribution,after(tensors)[0]).numpy()
            choice=tensors['action_mask'][:,:-2].sum(1).numpy()>1
            exact=float(divergence[choice].mean()) if choice.any() else 0.
            update=r['updates'][version];active=update['guidance_coefficient']>0
            check(f'v{version}:exact_choice_kl_record',abs(exact-update['exact_choice_kl_after'])<2e-5)
            check(f'v{version}:guidance_kl_budget',update['guidance_kl_guard_active']==active and (not active or exact<=float(r['settings']['rule_guidance']['max_choice_kl'])+1e-7))
            before_state=metadata['optimizer']['state'];after_state=after_metadata['optimizer']['state']
            check(f'v{version}:adam_accepted_steps_only',all(float(state['step'])-float(before_state.get(key,{}).get('step',0.))==update['minibatch_updates'] for key,state in after_state.items()))
        check(f'v{version}:updated_digest',parameter_digest(after)==r['updates'][version]['parameter_sha256'])
        check(f'v{version}:actor_updated',r['updates'][version]['actor_head_delta_l2']>0)
    if partial:check('saved_prefix_budget',count==r.get('completed_steps')==len(r['updates'])*T*workers)
    else:check('full_budget',count==expected and len(versions)==len(r['updates']))
    check('unique_worker_batch_ids',len(set(all_ids))==count)
    check('initial_model_digest',parameter_digest(load_checkpoint(directory/'initial_policy.pt')[0])==r['initial_model_sha256'])
    for i,report in enumerate(native):
        p=directory/f'worker_{i}';rows=by_worker[i];transitions=report['transitions']
        check(f'w{i}:native_safety',report['passed'] and all(report['checks'].values()))
        check(f'w{i}:exit',json.loads((directory/f'worker_{i}_exit.json').read_text())['exit_code']==0)
        check(f'w{i}:budget',len(rows)==len(transitions)==expected//workers)
        check(f'w{i}:source',all(hashlib.sha256((p/'source_snapshot'/rel).read_bytes()).hexdigest()==digest for rel,digest in report['source_sha256'].items()))
        with np.load(p/'training_rollout.npz') as recorded:
            check(f'w{i}:actor_inputs_and_actions',all(np.array_equal(np.stack([row[k] for row in rows]),recorded[k]) for k in recorded.files))
        if r['settings'].get('rule_guidance') is not None:
            actual_ids=[[pose['candidate_id'] if pose is not None else '' for pose in decision['batch']['slots']] for decision in report['decisions']]
            check(f'w{i}:teacher_ids_are_actual_candidates',np.array_equal(np.stack([row['candidate_ids'] for row in rows]),np.asarray(actual_ids)))
        check(f'w{i}:transitions',all(str(row['batch_id'])==t['batch_id'] and int(row['action'])==t['action'] and
            abs(float(row['reward'])-t['reward'])<1e-8 and bool(row['terminated'])==t['terminated'] and bool(row['truncated'])==t['truncated']
            for row,t in zip(rows,transitions)))
        if sensor_audits:
            from audit_isaac_depth_evidence import audit as depth
            from audit_execution_feedback import audit as feedback
            from audit_measured_reward import audit as reward
            from audit_curriculum_progress import audit as progress
            check(f'w{i}:depth',depth(p)==0);check(f'w{i}:feedback',feedback(p)==0)
            check(f'w{i}:reward',reward(p)['passed']);check(f'w{i}:progress',progress(p)==0)
    result=dict(passed=all(checks.values()),checks=checks,failures=errors,transitions=count,
        source_status_file=str(source),source_summary_sha256=hashlib.sha256(source_bytes).hexdigest(),
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sensor_audits_included=sensor_audits,
        scope='saved rollout/checkpoint prefix only; native physics and sensor audit pending' if partial else __doc__,
        partial=partial,requested_training_steps=expected,saved_policy_updates=len(r['updates']),
        full_training_complete=bool(not partial and r['status']=='complete' and r['passed']),
        decision_diagnostics=diagnostics,learning_improvement_proven=False)
    destination=output or directory/('parallel_partial_audit.json' if partial else 'parallel_audit.json')
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(destination)
    print(json.dumps(result,indent=2));return 0 if result['passed'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--sensor-audits',action='store_true');p.add_argument('--partial',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();raise SystemExit(audit(a.directory,sensor_audits=a.sensor_audits,partial=a.partial,output=a.output))
