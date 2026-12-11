#!/usr/bin/env python3
"""Fresh native/depth/reward audit and exact replay of evaluation decisions.

Supports greedy, seeded categorical, and rule evaluations. Sampling uses a
separate CPU generator; replay never substitutes argmax for recorded samples.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from audit_isaac_depth_evidence import audit as audit_depth
from audit_execution_feedback import audit as audit_feedback
from audit_measured_reward import audit as audit_reward
from audit_curriculum_progress import audit as audit_progress
from analyze_feedback_ablation import summarize
from racer_rmappo.candidate_ppo import load_checkpoint,parameter_digest
from racer_rmappo.outcome_policy import SCHEMA


def audit(directory,source_root,checkpoint=None):
    r=json.loads((directory/'report.json').read_text());checks={}
    checks['native']=bool(r['passed'] and all(r['checks'].values()))
    checks['depth']=audit_depth(directory)==0
    checks['feedback']=audit_feedback(directory)==0
    if r['task_config'].get('view_retry') is not None:
        from audit_view_retry import audit as audit_retry
        checks['view_retry']=audit_retry(directory)['passed']
    checks['reward']=audit_reward(directory)['passed']
    if r['task_config'].get('schema') in ('exploration_task_navigation_ppo_v4','exploration_task_completion_ppo_v5'):
        from audit_task_navigation import audit as audit_navigation
        checks['task_navigation']=audit_navigation(directory)['passed']
    if r['task_config'].get('task_completion') is not None:
        from audit_task_completion import audit as audit_completion
        checks['task_completion']=audit_completion(directory)['passed']
    checks['progress']=audit_progress(directory)==0
    checks['sources_exact']=all(hashlib.sha256((source_root/f).read_bytes()).hexdigest()==h for f,h in r['source_sha256'].items())
    for f in r['source_sha256']:
        dest=directory/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((source_root/f).read_bytes())
    checks['no_teacher_at_evaluation']='rule_guidance' not in r['task_config']['candidate_ppo']
    summary=summarize(directory)
    if checkpoint is not None:
        model,metadata=load_checkpoint(checkpoint,expected_schema=r['task_config'].get('schema',SCHEMA));model.eval();torch.set_num_threads(2)
        digest=parameter_digest(model);mode=r['task_config']['comparison'].get('network_action_mode','greedy')
        seed=r['task_config']['comparison'].get('action_sampling_seed',r['task_config']['comparison']['seed'])
        generator=torch.Generator(device='cpu').manual_seed(seed)
        replay=[];prob_errors=[];extra_exact=True
        with np.load(directory/'comparison_observations.npz') as data:
            actions=data['action'];mask=data['action_mask'].astype(bool)
            for i,saved in enumerate(actions):
                inputs={k:torch.as_tensor(data[k][i:i+1]) for k in ('candidates','ego','map_patch','task_map','present','action_mask')}
                with torch.no_grad():distribution,_=model(inputs)
                probs=distribution.probs.detach().cpu();greedy=int(probs.argmax(-1).item())
                action=int(torch.multinomial(probs,1,generator=generator).item()) if mode=='categorical' else greedy
                replay.append(action);row=r['comparison_records'][i]['selection']
                prob_errors.append(abs(float(probs[0,int(saved)])-row['selected_probability']))
                extra_exact &= row['reason']==('SAMPLED_NETWORK' if mode=='categorical' else 'GREEDY_NETWORK')
                if 'greedy_index' in row:
                    extra_exact &= row['greedy_index']==greedy and abs(row['wait_probability']-float(probs[0,-1]))<2e-6
            checks['actions_exact_seeded_replay']=np.array_equal(replay,actions)
            checks['probabilities_exact']=max(prob_errors,default=0.)<2e-6 and extra_exact
            checks['action_mask_and_transition_match']=all(mask[i,int(a)] and r['transitions'][i]['action']==int(a) for i,a in enumerate(actions))
            summary.update(wait_decisions=int(np.sum(actions==65)),wait_with_valid_pose=int(np.sum((actions==65)&mask[:,:64].any(1))),
                pose_decisions=int(np.sum(actions<64)),network_action_mode=mode,action_sampling_seed=seed if mode=='categorical' else None,
                checkpoint_parameter_sha256=digest,maximum_selected_probability_error=max(prob_errors,default=0.))
        checks['checkpoint_exact']=r['comparison_checkpoint']['sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        checks['loaded_parameters_unchanged']=parameter_digest(model)==digest
    else:
        checks['rule_only']=not r['ppo_connected'] and r['policy']=='region_comparison_rule'
    pa=json.loads((directory/'curriculum_progress_audit.json').read_text());summary['distinct_new_cells_with_completed_observation']=pa['episodes'][0]['unique_new_cells_at_completed_goals']
    summary['distinct_observed_headings']=len({round(g['pose']['yaw_rad'],5) for g in r['goals'] if g['status']=='OBSERVED' and g['completed']})
    summary['last_120_steps_new_voxels']=sum(t['new_sensor_voxels'] for t in r['transitions'][-120:])
    criteria=r['task_config'].get('outward_evaluation',dict(min_excursion_m=5.,min_continuous_outside_s=10.,far_view_min_x_m=5.))
    if set(criteria)!={'min_excursion_m','min_continuous_outside_s','far_view_min_x_m'}:
        raise ValueError('invalid outward evaluation criteria')
    if any(not np.isfinite(v) or v<=0 for v in criteria.values()):raise ValueError('invalid outward thresholds')
    far=any(g['completed'] and g['status']=='OBSERVED' and g['pose']['position_m'][0]>=criteria['far_view_min_x_m'] for g in r['goals'])
    outward=dict(excursion=summary['max_excursion_m']>=criteria['min_excursion_m'],
        sustained_outside=summary['longest_outside_launch_s']>=criteria['min_continuous_outside_s'],completed_far_view=far)
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,summary=summary,outward_criteria=criteria,outward_checks=outward,outward_gate_passed=all(checks.values()) and all(outward.values()),
        initial_observation_sha256=r['comparison_summary']['initial_observation_sha256'],report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),learning_improvement_proven=False,region_completion_proven=bool(checks.get('task_completion') and any(t.get('successful',False) for t in r['transitions'])),swarm_proven=False)
    (directory/'evaluation_gate.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path);a=p.parse_args()
    r=audit(a.directory,a.source_root,a.checkpoint);print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
