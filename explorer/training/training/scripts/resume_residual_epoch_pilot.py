#!/usr/bin/env python3
"""Bounded epoch trial after explicit review of a failed control evaluation.

The original all-runs-pass gate remains failed. A failed old-candidate control
may be compared only when its planning termination and all evidence are checked.
Every new-candidate pretraining evaluation must still pass the original safety
and integrity audits. Never promote these checkpoints or extend their budget.
"""
import argparse,hashlib,importlib.util,json,os,shutil,sys,time,traceback
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def isolated_plot_command(command):
    # /usr/bin/env only cleans the plotting child; keep the Isaac parent intact.
    cleaned=['/usr/bin/env']
    for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):cleaned.extend(['-u',key])
    return cleaned+['PYTHONNOUSERSITE=1','MPLBACKEND=Agg',
        'MPLCONFIGDIR='+str(Path(command[-1])/'matplotlib_cache'),*map(str,command)]


def completed_arm(out,epochs,parent_sha):
    directory=out/f'epochs{epochs}/segment_000'
    report=json.loads((directory/'report.json').read_text());audit=json.loads((directory/'vector_ppo_audit.json').read_text())
    execution=json.loads((directory/'execution.json').read_text())
    if (not report['passed'] or not audit['passed'] or audit['report_sha256']!=sha(directory/'report.json') or
            audit['total_samples']!=3072 or audit['native_ppo_updates']!=4 or
            execution['exit_code']!=0 or not execution['native_shutdown_returned'] or
            report['completed_samples']!=3072 or report['initial_train_steps']!=19968 or
            report['epoch_benchmark']['parent_sha256']!=parent_sha or report['epoch_benchmark']['epochs']!=epochs):
        raise ValueError('completed training and matching native audit required')
    import torch
    checkpoint=directory/'checkpoint_4.pt';meta=torch.load(checkpoint,map_location='cpu',weights_only=True)
    contract=meta['native_vector_state']['contract']
    if (meta['train_steps']!=23040 or contract.get('epoch_benchmark')!='epochs4vs6_residual_v1' or
            contract['task_config']['candidate_ppo']['epochs']!=epochs):raise ValueError('completed branch checkpoint differs')
    progress=[json.loads(line) for line in (directory/'training_progress.jsonl').read_text().splitlines()]
    if [p['completed_samples'] for p in progress]!=[768,1536,2304,3072] or any(p['initial_train_steps']!=19968 for p in progress):
        raise ValueError('complete saved update history required')
    return dict(epochs=epochs,samples=3072,updates=4,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        initial_parameter_sha256=report['initial_parameter_sha256'],passed=True,
        mean_rewards=[p['mean_reward'] for p in progress],learner_updates=[p['latest_update'] for p in progress])


def eligibility(rows):
    names={'seed17_residual','seed41_baseline','seed41_residual','seed73_baseline','seed73_residual'}
    by={r['case']:r for r in rows}
    if len(rows)!=5 or set(by)!=names:return dict(passed=False,checks=dict(all_cases=False))
    pairs=[(by[f'seed{s}_baseline'],by[f'seed{s}_residual']) for s in (41,73)]
    checks=dict(all_cases=True,all_evidence_valid=all(r['evidence_valid'] for r in rows),
        old_failures_explicit=all(a['passed'] or a['reviewed_planning_failure'] for a,b in pairs),
        every_new_candidate_run_passed=all(by[f'seed{s}_residual']['passed'] for s in (17,41,73)),
        original_reproduced=by['seed17_residual']['complete'] and by['seed17_residual']['decisions']==83,
        paired_initial_observations=all(bool(a['initial_observation_sha256']) and a['initial_observation_sha256']==b['initial_observation_sha256'] for a,b in pairs),
        no_lost_success=all(not a['complete'] or b['complete'] for a,b in pairs),
        heldout_success=any(b['complete'] for a,b in pairs),
        classified_not_lower=sum(b['classified_cells'] for a,b in pairs)>=sum(a['classified_cells'] for a,b in pairs))
    return dict(passed=all(checks.values()),checks=checks,scope='Reviewed engineering pilot; original gate not rewritten; no statistical success claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original-review','layout-review','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resume-after-plot-failure',action='store_true',help='Reuse audited epoch4 data; recover plots and remaining evaluations/epoch6 only')
    a=p.parse_args();old=a.original_review.resolve();layout=a.layout_review.resolve();out=a.output.resolve()
    protocol=json.loads((old/'protocol.json').read_text());frozen=Path(protocol['source_root'])
    original=module('frozen_epoch_review',frozen/'training/scripts/run_residual_epoch_review.py')
    failure=module('reviewed_layout_failure',old/'complete_layouts_driver.py')
    recovered=None
    if a.resume_after_plot_failure:
        prior=json.loads((out/'status.json').read_text());saved_protocol=json.loads((out/'protocol.json').read_text())
        if (prior['stage']!='review_required' or prior['case']!='epochs4_plot_vector_learning.py' or
                prior['training_results'] or prior['evaluation_results'] or (out/'epochs6').exists() or
                saved_protocol['original_protocol']!=str(old/'protocol.json') or saved_protocol['layout_review']!=str(layout) or
                (out/'plot_recovery.json').exists()):raise ValueError('only the reviewed epoch4 plotting failure may be resumed')
        for key in ('driver_pid','child_pid'):
            try:os.kill(prior[key],0)
            except ProcessLookupError:pass
            else:raise ValueError('previous process is still alive')
        recovered=completed_arm(out,4,protocol['parent_sha256'])
        save(out/'status_before_plot_recovery.json',prior)
        save(out/'plot_recovery.json',dict(driver_sha256=sha(Path(__file__)),original_protocol_sha256=sha(out/'protocol.json'),
            reused_arm=recovered,new_sampling_for_epochs4=0,remaining_training_samples=3072,plot_child_environment_isolated=True))
    else:out.mkdir(parents=True,exist_ok=False)
    protocol.update(scope=__doc__,original_protocol=str(old/'protocol.json'),layout_review=str(layout),
        initial_train_steps=19968,eligibility_rule='allow audited planning failure in old-candidate controls only; require every residual pretraining run to pass all original safety/integrity checks',
        driver_sha256=sha(Path(__file__)),failure_classifier_sha256=sha(old/'complete_layouts_driver.py'))
    if not a.resume_after_plot_failure:save(out/'protocol.json',protocol)
    else:protocol=saved_protocol
    state=dict(stage='awaiting_layout_review',driver_pid=os.getpid(),active_native_jobs=False,training_started=False,
        production_train_steps=19968,experimental_samples_saved=0)
    save(out/'status.json',state)
    try:
        while True:
            if (out/'STOP_AFTER_CASE').exists():raise InterruptedError('requested stop before training')
            s=json.loads((layout/'status.json').read_text())
            if s['stage']=='diagnostics_complete_needs_review':break
            if s['stage']=='review_required':raise RuntimeError('layout diagnostics stopped; review required')
            os.kill(s['driver_pid'],0)
            time.sleep(10)
        checkpoint=Path(protocol['parent_checkpoint'])
        if sha(checkpoint)!=protocol['parent_sha256']:raise ValueError('production parent changed')
        if not all(sha(frozen/k)==v for k,v in json.loads((old/'frozen_sources.json').read_text()).items()):raise ValueError('frozen code changed')
        for row in s['results']:
            directory=Path(row['directory']);report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
            if sha(directory/'report.json')!=row['report_sha256'] or gate['report_sha256']!=row['report_sha256'] or sha(directory/'evaluation_gate.json')!=row['evaluation_gate_sha256']:
                raise ValueError('stale layout evidence')
            if row['passed']:
                if not gate['passed'] or not report['passed'] or row['execution']['exit_code']!=0 or not row['execution']['native_shutdown_returned']:raise ValueError('invalid passing case')
            elif not failure.reviewed_planning_failure(report,gate,row['execution'],json.loads((directory/'curriculum_progress_audit.json').read_text())):
                raise ValueError('unreviewed failing control')
        decision=eligibility(s['results']);save(out/'eligibility.json',dict(decision,source_comparison_sha256=sha(layout/'comparison.json')))
        if not decision['passed']:
            state.update(stage='validation_needs_review',eligibility=decision);save(out/'status.json',state);return
        if shutil.disk_usage(out).free<(21.5 if recovered else 29.5)*1024**3:raise RuntimeError('insufficient storage for remaining bounded arms')

        class ReviewedPilot(original.Review):
            def run(self,command,name,stage,native=False):
                if stage=='plotting':command=isolated_plot_command(command)
                return super().run(command,name,stage,native)

            def evaluate(self,name,seed,variant,checkpoint,stage):
                try:return super().evaluate(name,seed,variant,checkpoint,stage)
                except RuntimeError:
                    directory=self.out/name;execution_path=self.out/(name+'_execution.json')
                    if not execution_path.exists() or not (directory/'report.json').exists():raise
                    execution=json.loads(execution_path.read_text())
                    if execution.get('exit_code')!=2 or not execution.get('native_shutdown_returned'):raise
                    try:
                        self.run([sys.executable,str(self.frozen/'training/scripts/audit_candidate_evaluation.py'),str(directory),
                            '--source-root',str(self.frozen),'--checkpoint',str(checkpoint)],name+'_audit','auditing')
                    except RuntimeError:
                        audit_execution=json.loads((self.out/(name+'_audit_execution.json')).read_text())
                        if audit_execution['exit_code']!=2:raise
                    report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
                    progress=json.loads((directory/'curriculum_progress_audit.json').read_text())
                    if gate['report_sha256']!=sha(directory/'report.json') or not failure.reviewed_planning_failure(report,gate,execution,progress):raise
                    completion=report['task_completion_checks'][-1];summary=report['comparison_summary']
                    return dict(case=name,seed=seed,variant=variant,passed=False,evidence_valid=True,reviewed_planning_failure=True,
                        **execution,complete=False,classified_cells=completion['observed_classified_cells'],decisions=summary['decisions'],
                        summary=summary,initial_observation_sha256=summary['initial_observation_sha256'],report_sha256=sha(directory/'report.json'),
                        checkpoint_sha256=sha(checkpoint),failure='NO_SAFE_BRAKE')

        run=ReviewedPilot(out);run.state['validation_results']=s['results']
        if recovered:run.state.update(training_started=True,experimental_samples_saved=3072,current_branch_saved_steps=23040,current_branch_updates=4)
        run.publish()
        for epochs in (4,6):
            if epochs==4 and recovered:
                result=recovered
                for script in ('plot_vector_learning.py','plot_vector_training_details.py'):
                    run.run(['/home/lww4090/anaconda3/bin/python3',str(frozen/'training/scripts'/script),str(out/'epochs4')],
                        'epochs4_'+script+'_recovered','plotting')
            else:result=run.train(epochs)
            run.state['training_results'].append(result)
            run.publish(experimental_samples_saved=sum(r['samples'] for r in run.state['training_results']))
            for seed in (17,41,73):
                run.state['evaluation_results'].append(run.evaluate(f'epochs{epochs}_seed{seed}_eval',seed,'residual',Path(result['checkpoint']),'evaluating_trained_branch'));run.publish()
        import numpy as np
        paired={}
        for world in range(4):
            with np.load(out/f'epochs4/segment_000/env_{world}/training_rollout.npz') as x,np.load(out/f'epochs6/segment_000/env_{world}/training_rollout.npz') as y:
                paired[f'world_{world}']=all(np.array_equal(x[k][:192],y[k][:192]) for k in ('candidates','ego','map_patch','task_map','present','action_mask','action','reward'))
        equal=len({r['initial_parameter_sha256'] for r in run.state['training_results']})==1
        save(out/'comparison.json',dict(protocol=protocol,training=run.state['training_results'],fixed_evaluations=run.state['evaluation_results'],
            first_batch_checks=paired,identical_initial_models=equal,comparable=equal and all(paired.values()),production_promoted=False,automatically_selected_winner=None))
        run.publish(stage='comparison_complete',comparable=equal and all(paired.values()))
    except BaseException:
        if 'run' in locals():run.publish(stage='review_required',error=traceback.format_exc())
        else:state.update(stage='review_required',error=traceback.format_exc());save(out/'status.json',state)
        raise


if __name__=='__main__':main()
