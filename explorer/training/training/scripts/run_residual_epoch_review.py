#!/usr/bin/env python3
"""Validate residual candidates on held-out layouts, then bounded epoch 4/6 trials.

Every flight and training sample is native Isaac. Both learning arms copy the
same production learner/Adam/RNG and add 3072 samples each. No branch is promoted
automatically; four updates per arm are a pilot, not a convergence comparison.
"""
import argparse,copy,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def plotting_environment(directory):
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):env.pop(key,None)
    env.update(MPLCONFIGDIR=str(Path(directory)/'matplotlib_cache'),MPLBACKEND='Agg',PYTHONNOUSERSITE='1')
    return env


def validation_gate(rows):
    by_name={r['case']:r for r in rows}
    names=['seed17_residual','seed41_baseline','seed41_residual','seed73_baseline','seed73_residual']
    if len(rows)!=len(names) or set(by_name)!=set(names):return dict(passed=False,checks=dict(all_cases=False))
    pairs=[(by_name[f'seed{s}_baseline'],by_name[f'seed{s}_residual']) for s in (41,73)]
    base=by_name['seed17_residual']
    checks=dict(all_cases=True,all_native_and_audits_passed=all(r['passed'] for r in rows),
        seed17_integration_reproduced=bool(base['complete'] and base['decisions']==83),
        paired_initial_observations_equal=all(a['initial_observation_sha256']==b['initial_observation_sha256'] and a['initial_observation_sha256'] for a,b in pairs),
        no_lost_heldout_success=all(not a['complete'] or b['complete'] for a,b in pairs),
        heldout_residual_success_exists=any(b['complete'] for a,b in pairs),
        heldout_total_classified_not_lower=sum(b['classified_cells'] for a,b in pairs)>=sum(a['classified_cells'] for a,b in pairs))
    return dict(passed=all(checks.values()),checks=checks,
        scope='Predeclared engineering gate on two held-out layouts, not statistical generalization.')


def prepare(parent_run,prior_review,out):
    import numpy as np
    import yaml
    from racer_rmappo.outdoor_curriculum import outdoor_layout,aabb
    from racer_rmappo.residual_views import DEFAULT_CONFIG
    from racer_rmappo.scaling_selection import review_completed_checkpoint
    parent_state=json.loads((parent_run/'status.json').read_text());checkpoint=Path(parent_state['latest_checkpoint'])
    parent_evidence=review_completed_checkpoint(checkpoint)
    if parent_evidence['saved_train_steps']!=19968:raise ValueError('expected the reviewed 19968 parent')
    prior=json.loads((prior_review/'status.json').read_text())
    if prior['stage']!='evaluation_complete' or not prior['all_native_and_audits_passed'] or prior['active_native_jobs']:
        raise ValueError('completed native residual prototype required')
    for name in ('rule','ppo_19968'):
        directory=prior_review/name;gate=json.loads((directory/'evaluation_gate.json').read_text())
        if not gate['passed'] or gate['report_sha256']!=sha(directory/'report.json'):raise ValueError('prototype audit stale')
    prior_protocol=json.loads((prior_review/'protocol.json').read_text())
    if prior_protocol['checkpoint_sha256']!=sha(checkpoint):raise ValueError('prototype used a different parent')
    if shutil.disk_usage(ROOT).free<31.5*1024**3:raise RuntimeError('need 31.5 GiB for trials, evaluations and reserve')
    out.mkdir(parents=True,exist_ok=False);prepared=out/'prepared/training'
    for relative in ('training/racer_rmappo','training/scripts','configs'):
        shutil.copytree(ROOT/relative,prepared/relative,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (prepared/'third_party').symlink_to((ROOT/'third_party').resolve(),target_is_directory=True)
    configs=prepared/'configs/residual_epoch_review';configs.mkdir()
    base_task=yaml.safe_load((prepared/'configs/exploration_v5_task_completion.yaml').read_text())
    base_cfg=yaml.safe_load((prepared/'configs/exploration_v5_task_completion_isaac.yaml').read_text())
    static=[]
    for seed in (17,41,73):
        obstacles=outdoor_layout(seed)['trees']
        if seed==17 and obstacles!=base_task['scene_override']['obstacles']:raise ValueError('original layout generator changed')
        region=base_task['region_tasks']['regions']['east_patch'];mc=base_task['map']
        for lower,upper in [(mc['surveyed_launch_min_m'],mc['surveyed_launch_max_m']),(region['lower'],region['upper'])]:
            if any(np.all(aabb(o)[0]<upper) and np.all(aabb(o)[1]>lower) for o in obstacles):
                raise ValueError('strict volume task/launch fixture intersects an obstacle')
        cfg=copy.deepcopy(base_cfg);cfg['scene']['obstacles']=copy.deepcopy(obstacles)
        (configs/f'seed{seed}_isaac.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        for variant in ('baseline','residual'):
            task=copy.deepcopy(base_task);task['scene_override']['obstacles']=copy.deepcopy(obstacles)
            if variant=='residual':task['residual_views']=dict(DEFAULT_CONFIG)
            (configs/f'seed{seed}_{variant}.yaml').write_text(yaml.safe_dump(task,sort_keys=False))
        static.append(dict(seed=seed,tree_count=4,buildings=0,clear_task_fixture=True,
                           obstacles_sha256=hashlib.sha256(json.dumps(obstacles,sort_keys=True).encode()).hexdigest()))
    for epochs in (4,6):
        task=copy.deepcopy(base_task);task['residual_views']=dict(DEFAULT_CONFIG);task['candidate_ppo']['epochs']=epochs
        (configs/f'train_epochs{epochs}.yaml').write_text(yaml.safe_dump(task,sort_keys=False))
    frozen=out/'frozen/training';frozen.parent.mkdir();prepared.rename(frozen)
    save(out/'frozen_sources.json',{str(p.relative_to(frozen)):sha(p) for p in frozen.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')})
    save(out/'parent_review.json',parent_evidence)
    save(out/'protocol.json',dict(scope=__doc__,source_root=str(frozen),parent_checkpoint=str(checkpoint),
        parent_sha256=sha(checkpoint),parent_steps=19968,static_layouts=static,
        validation_cases=['seed17_residual','seed41_baseline','seed41_residual','seed73_baseline','seed73_residual'],
        validation_gate='seed17 reproduces 83-decision completion; all audits; paired initial observations; at least one held-out success; no lost successes; total classified not lower',
        training_arms=[dict(epochs=e,num_envs=4,steps_per_world=192,updates=4,new_samples=3072,branch_final_steps=23040) for e in (4,6)],
        total_new_experimental_samples=6144,automatic_production_promotion=False,automatic_long_continuation=False,
        evaluation_seeds=[17,41,73],evaluation_steps=120,training_scene_seed=17,
        episode_steps=120,minibatch_size=128,learning_rate=.0003,unchanged_reward_sensor_safety=True,
        reset_mode='joint_on_any_episode_end',independent_reset_not_yet_implemented=True,
        initial_free_space='surveyed launch only; all other mapping from rendered depth',
        pilot_limit='one initialization, four updates per arm; report descriptive results only'))


class Review:
    def __init__(self,out):
        self.out=out;self.protocol=json.loads((out/'protocol.json').read_text())
        self.frozen=Path(self.protocol['source_root']);self.configs=self.frozen/'configs/residual_epoch_review'
        self.checkpoint=Path(self.protocol['parent_checkpoint'])
        self.state=dict(stage='starting',driver_pid=os.getpid(),active_native_jobs=False,production_train_steps=19968,
            training_started=False,experimental_samples_saved=0,validation_results=[],training_results=[],evaluation_results=[])

    def publish(self,**changes):self.state.update(changes);save(self.out/'status.json',self.state)

    def run(self,command,name,stage,native=False):
        if (self.out/'STOP_AFTER_CASE').exists():raise InterruptedError('stopped at requested case boundary')
        if native and shutil.disk_usage(self.out).free<8*1024**3:raise RuntimeError('native disk reserve reached')
        save(self.out/(name+'_command.json'),list(map(str,command)))
        with (self.out/(name+'.log')).open('w') as log:
            env=plotting_environment(command[-1]) if stage=='plotting' else None
            child=subprocess.Popen(command,cwd=self.frozen,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)
            self.publish(stage=stage,case=name,active_native_jobs=native,child_pid=child.pid)
            while child.poll() is None:
                if native and shutil.disk_usage(self.out).free<4*1024**3:
                    child.send_signal(2);child.wait(timeout=60);raise RuntimeError('diagnostic disk floor reached')
                if stage=='training':
                    progress=self.out/name/'segment_000/progress.json'
                    if progress.exists():
                        p=json.loads(progress.read_text())
                        finished=sum(r['samples'] for r in self.state['training_results'])
                        self.publish(experimental_samples_saved=finished+p['completed_samples'],
                            current_branch_saved_steps=p['initial_train_steps']+p['completed_samples'],current_branch_updates=p['updates'])
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:pass
        self.publish(active_native_jobs=False)
        result=dict(exit_code=child.returncode)
        if native:result['native_shutdown_returned']='ISAAC_NATIVE_SHUTDOWN_RETURNED' in (self.out/(name+'.log')).read_text(errors='replace')
        save(self.out/(name+'_execution.json'),result)
        if child.returncode or (native and not result['native_shutdown_returned']):raise RuntimeError(name+' failed; no automatic retry')
        return result

    def evaluate(self,name,seed,variant,checkpoint,stage):
        directory=self.out/name
        command=[sys.executable,'-u',str(self.frozen/'training/scripts/diagnose_isaac_native_planner.py'),
            '--headless','--case','candidate_compare','--comparison-policy','ppo',
            '--config',str(self.configs/f'seed{seed}_isaac.yaml'),
            '--task-config',str(self.configs/f'seed{seed}_{variant}.yaml'),
            '--vehicle-config',str(self.frozen/'configs/exploration_v3_vehicle.yaml'),
            '--checkpoint',str(checkpoint),'--record-depth','--output',str(directory)]
        execution=self.run(command,name,stage,True)
        self.run([sys.executable,str(self.frozen/'training/scripts/audit_candidate_evaluation.py'),str(directory),
            '--source-root',str(self.frozen),'--checkpoint',str(checkpoint)],name+'_audit','auditing')
        report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
        assert gate['passed'] and gate['report_sha256']==sha(directory/'report.json')
        summary=report['comparison_summary'];completion=report['task_completion_checks'][-1]
        return dict(case=name,seed=seed,variant=variant,passed=gate['passed'],**execution,
            complete=completion['complete'],classified_cells=completion['observed_classified_cells'],
            decisions=summary['decisions'],initial_observation_sha256=summary['initial_observation_sha256'],
            summary=summary,checkpoint_sha256=sha(checkpoint),report_sha256=sha(directory/'report.json'))

    def train(self,epochs):
        name=f'epochs{epochs}';arm=self.out/name;arm.mkdir();directory=arm/'segment_000'
        save(arm/'protocol.json',dict(initial_train_steps=19968,history_parent_checkpoint=str(self.checkpoint),
            epochs=epochs,new_experimental_samples=3072,production_promotion=False,flight_bound_protocol='tracking_tube_v2'))
        if shutil.disk_usage(self.out).free<21.5*1024**3:raise RuntimeError('insufficient training storage reserve')
        self.publish(training_started=True)
        execution=self.run([sys.executable,'-u',str(self.frozen/'training/scripts/train_vector_candidate_pilot.py'),
            '--config',str(self.configs/'seed17_isaac.yaml'),'--task-config',str(self.configs/f'train_epochs{epochs}.yaml'),
            '--num-envs','4','--steps','192','--updates','4','--episode-steps','120',
            '--epoch-benchmark-from',str(self.checkpoint),'--output',str(directory)],name,'training',True)
        save(directory/'execution.json',execution)
        self.run([sys.executable,str(self.frozen/'training/scripts/audit_vector_candidate_ppo.py'),str(directory),
            '--source-root',str(self.frozen)],name+'_audit','auditing')
        report=json.loads((directory/'report.json').read_text());audit=json.loads((directory/'vector_ppo_audit.json').read_text())
        if not audit['passed'] or audit['total_samples']!=3072 or audit['report_sha256']!=sha(directory/'report.json'):
            raise RuntimeError('training segment not fully audited')
        progress=[json.loads(line) for line in (directory/'training_progress.jsonl').read_text().splitlines()]
        save(arm/'progress.json',progress)
        for script in ('plot_vector_learning.py','plot_vector_training_details.py'):
            self.run(['/home/lww4090/anaconda3/bin/python3',str(self.frozen/'training/scripts'/script),str(arm)],name+'_'+script,'plotting')
        return dict(epochs=epochs,samples=3072,updates=4,checkpoint=str(directory/'checkpoint_4.pt'),
            initial_parameter_sha256=report['initial_parameter_sha256'],passed=True,
            mean_rewards=[p['mean_reward'] for p in progress],learner_updates=[p['latest_update'] for p in progress])

    def execute(self):
        try:
            assert sha(self.checkpoint)==self.protocol['parent_sha256']
            assert all(sha(self.frozen/p)==h for p,h in json.loads((self.out/'frozen_sources.json').read_text()).items())
            for name in self.protocol['validation_cases']:
                seed=int(name.split('_')[0][4:]);variant=name.split('_')[1]
                self.state['validation_results'].append(self.evaluate(name,seed,variant,self.checkpoint,'validating_candidates'))
                self.publish()
            gate=validation_gate(self.state['validation_results']);save(self.out/'validation_gate.json',gate)
            if not gate['passed']:
                self.publish(stage='validation_needs_review',training_started=False);return
            for epochs in (4,6):
                result=self.train(epochs);self.state['training_results'].append(result)
                self.publish(experimental_samples_saved=sum(r['samples'] for r in self.state['training_results']))
                for seed in self.protocol['evaluation_seeds']:
                    self.state['evaluation_results'].append(self.evaluate(f'epochs{epochs}_seed{seed}_eval',seed,'residual',
                        Path(result['checkpoint']),'evaluating_trained_branch'));self.publish()
            import numpy as np
            first_batch_checks={}
            for world in range(4):
                with np.load(self.out/f'epochs4/segment_000/env_{world}/training_rollout.npz') as a, np.load(self.out/f'epochs6/segment_000/env_{world}/training_rollout.npz') as b:
                    first_batch_checks[f'world_{world}']=all(np.array_equal(a[k][:192],b[k][:192]) for k in ('candidates','ego','map_patch','task_map','present','action_mask','action','reward'))
            equal_models=len({r['initial_parameter_sha256'] for r in self.state['training_results']})==1
            save(self.out/'comparison.json',dict(protocol=self.protocol,training=self.state['training_results'],
                fixed_evaluations=self.state['evaluation_results'],first_batch_checks=first_batch_checks,
                identical_initial_models=equal_models,comparable=equal_models and all(first_batch_checks.values()),
                automatically_selected_winner=None,production_promoted=False))
            self.publish(stage='comparison_complete',first_batch_checks=first_batch_checks,comparable=equal_models and all(first_batch_checks.values()))
        except InterruptedError as e:self.publish(stage='stopped_at_case_boundary',error=str(e))
        except BaseException:
            self.publish(stage='review_required',error=traceback.format_exc());raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent-run','prior-review','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true');a=p.parse_args();out=a.output.resolve()
    if not out.exists():prepare(a.parent_run.resolve(),a.prior_review.resolve(),out)
    if a.prepare_only:return
    if (out/'status.json').exists():raise ValueError('do not rerun a started review')
    Review(out).execute()


if __name__=='__main__':main()
