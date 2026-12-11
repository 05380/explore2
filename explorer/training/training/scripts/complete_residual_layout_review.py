#!/usr/bin/env python3
"""Complete the missing fixed-policy layout pairs after a reviewed failure.

Uses the original frozen simulator/configs/checkpoint. Keeps planning failures
as failures, audits their evidence, and NEVER launches or approves training.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,traceback
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)


def reviewed_planning_failure(report,gate,execution,progress):
    """Allow collection of other diagnostic cases, never change a failing gate."""
    checks=report.get('checks',{});ts=report.get('transitions',[])
    return bool(execution.get('exit_code')==2 and execution.get('native_shutdown_returned') and
        not report.get('exception') and not report.get('passed') and ts and
        {k for k,v in checks.items() if not v}=={'no_safety_abort','full_budget'} and
        all(checks.get(k) for k in ('no_collision_or_oob','obstacle_gap','timing','tracking_within_margin')) and
        ts[-1].get('failure')=='NO_SAFE_BRAKE' and ts[-1].get('terminated') and
        not ts[-1].get('successful') and not ts[-1].get('truncated') and
        ts[-1]['reward_components'].get('terminal_failure')==-10. and
        any(p.get('kind')=='BRAKE' and p.get('trajectory') is None and
            p.get('rejected_at_time_s')==ts[-1]['end_time_s'] and not p.get('certificate',{}).get('passed',True)
            for p in report.get('plans',[])) and
        not gate.get('passed') and {k for k,v in gate.get('checks',{}).items() if not v}=={'native','progress'} and
        all(gate.get('checks',{}).get(k) for k in ('depth','feedback','reward','task_navigation','task_completion',
            'sources_exact','no_teacher_at_evaluation','actions_exact_seeded_replay','probabilities_exact',
            'action_mask_and_transition_match','checkpoint_exact','loaded_parameters_unchanged')) and
        progress.get('failures')==['native_integrity_and_safety'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();old=a.review.resolve();out=a.output.resolve()
    protocol=json.loads((old/'protocol.json').read_text());frozen=Path(protocol['source_root'])
    checkpoint=Path(protocol['parent_checkpoint']);config=frozen/'configs/residual_epoch_review'
    previous=json.loads((old/'status.json').read_text())
    if previous['stage']!='review_required' or previous['case']!='seed41_baseline':raise ValueError('unexpected parent status')
    if sha(checkpoint)!=protocol['parent_sha256']:raise ValueError('parent checkpoint changed')
    hashes=json.loads((old/'frozen_sources.json').read_text())
    if not all(sha(frozen/k)==v for k,v in hashes.items()):raise ValueError('original frozen source changed')
    out.mkdir(parents=True,exist_ok=False)
    state=dict(stage='starting',driver_pid=os.getpid(),active_native_jobs=False,new_training_steps=0,results=[])
    def publish(**v):state.update(v);save(out/'status.json',state)
    def run(command,name,native=False):
        if (out/'STOP_AFTER_CASE').exists():raise InterruptedError('requested boundary stop')
        if shutil.disk_usage(out).free<8*1024**3:raise RuntimeError('disk reserve')
        save(out/(name+'_command.json'),list(map(str,command)))
        with (out/(name+'.log')).open('w') as log:
            child=subprocess.Popen(command,cwd=frozen,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            publish(stage='evaluating' if native else 'auditing',case=name,child_pid=child.pid,active_native_jobs=native)
            code=child.wait()
        execution=dict(exit_code=code)
        if native:execution['native_shutdown_returned']='ISAAC_NATIVE_SHUTDOWN_RETURNED' in (out/(name+'.log')).read_text(errors='replace')
        save(out/(name+'_execution.json'),execution);publish(active_native_jobs=False)
        return execution
    def summarize(directory,name,execution):
        report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
        if gate['report_sha256']!=sha(directory/'report.json'):raise ValueError('stale evaluation audit')
        clean=execution['exit_code']==0 and execution['native_shutdown_returned'] and gate['passed']
        progress=json.loads((directory/'curriculum_progress_audit.json').read_text())
        known_failure=reviewed_planning_failure(report,gate,execution,progress)
        if not (clean or known_failure):raise RuntimeError(name+': unreviewed runtime, physical or evidence failure')
        summary=report['comparison_summary'];completion=report['task_completion_checks'][-1]
        row=dict(case=name,directory=str(directory),passed=bool(clean),evidence_valid=True,
            reviewed_planning_failure=known_failure,complete=completion['complete'],
            classified_cells=completion['observed_classified_cells'],decisions=summary['decisions'],
            initial_observation_sha256=summary['initial_observation_sha256'],summary=summary,
            failure=report['transitions'][-1]['failure'],report_sha256=sha(directory/'report.json'),
            evaluation_gate_sha256=sha(directory/'evaluation_gate.json'),execution=execution)
        state['results'].append(row);publish();return row
    try:
        save(out/'protocol.json',dict(scope=__doc__,original_review=str(old),original_protocol_sha256=sha(old/'protocol.json'),
            frozen_source=str(frozen),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
            cases=['seed41_residual','seed73_baseline','seed73_residual'],maximum_decisions_per_case=120,
            original_gate_unchanged=True,automatic_training=False,driver_sha256=sha(Path(__file__))))
        for name in ('seed17_residual','seed41_baseline'):
            summarize(old/name,name,json.loads((old/(name+'_execution.json')).read_text()))
        for name in ('seed41_residual','seed73_baseline','seed73_residual'):
            seed,variant=name.split('_');directory=out/name
            execution=run([sys.executable,'-u',str(frozen/'training/scripts/diagnose_isaac_native_planner.py'),
                '--headless','--case','candidate_compare','--comparison-policy','ppo',
                '--config',str(config/(seed+'_isaac.yaml')),'--task-config',str(config/(name+'.yaml')),
                '--vehicle-config',str(frozen/'configs/exploration_v3_vehicle.yaml'),
                '--checkpoint',str(checkpoint),'--record-depth','--output',str(directory)],name,True)
            if execution['exit_code'] not in (0,2) or not execution['native_shutdown_returned']:
                raise RuntimeError(name+': runtime failed')
            result=run([sys.executable,str(frozen/'training/scripts/audit_candidate_evaluation.py'),str(directory),
                '--source-root',str(frozen),'--checkpoint',str(checkpoint)],name+'_audit')
            if result['exit_code'] not in (0,2):raise RuntimeError(name+': audit crashed')
            summarize(directory,name,execution)
        import importlib.util
        spec=importlib.util.spec_from_file_location('original_review',frozen/'training/scripts/run_residual_epoch_review.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        save(out/'comparison.json',dict(results=state['results'],original_validation_gate=module.validation_gate(state['results']),
            production_train_steps=19968,new_training_steps=0,training_approved=False))
        publish(stage='diagnostics_complete_needs_review')
    except BaseException:
        publish(stage='review_required',error=traceback.format_exc());raise


if __name__=='__main__':main()
