#!/usr/bin/env python3
"""Bounded Isaac evaluation of residual proposals in an isolated source copy.

No learning or production mapper/reward changes. Reuse the audited baseline
source and add <=8 map-only pose proposals when <=8 task cells are unresolved.
Also expose their targeted regional visibility in the existing feature slot.
Rule and the unchanged latest PPO choose from the same revised candidates.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)


def prepare(baseline,output):
    status=json.loads((baseline/'status.json').read_text())
    if not status['all_native_and_audits_passed'] or status['active_native_jobs']:
        raise ValueError('completed audited baseline required')
    protocol=json.loads((baseline/'protocol.json').read_text())
    checkpoint=Path(list(protocol['checkpoint_sha256'])[-1])
    if sha(checkpoint)!=protocol['checkpoint_sha256'][str(checkpoint)]:raise ValueError('checkpoint changed')
    source=Path(protocol['source_root'])
    original_hashes=json.loads((baseline/'frozen_sources.json').read_text())
    if any(sha(source/p)!=h for p,h in original_hashes.items()):raise ValueError('baseline source changed')
    for row in status['results']:
        directory=baseline/row['case'];gate=json.loads((directory/'evaluation_gate.json').read_text())
        if not gate['passed'] or gate['report_sha256']!=sha(directory/'report.json'):
            raise ValueError('baseline audit is missing or stale')
    output.mkdir(parents=True,exist_ok=False);prepared=output/'prepared/training'
    for rel in ('training/racer_rmappo','training/scripts','configs'):
        shutil.copytree(source/rel,prepared/rel,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (prepared/'third_party').symlink_to((source/'third_party').resolve(),target_is_directory=True)
    module='training/racer_rmappo/residual_views.py'
    shutil.copy2(ROOT/module,prepared/module)
    # Create the experimental source BEFORE freezing. Existing snapshots and
    # the live collector remain untouched; fail if integration anchors differ.
    replacements={
      'training/racer_rmappo/task_navigation.py':(
        '        self._navigation_proposal = audit\n        return batch, features',
        "        from .residual_views import augment_residual_views\n"
        "        batch, features, residual_audit = augment_residual_views(snapshot, batch, features,\n"
        "            self.grid.mask(self.assignment), self.state['position_m'], self.safe, self.camera,\n"
        "            clearance_m=self.clearance, bounds=self.bounds, local_route_m=self.pc['local_route_m'],\n"
        "            continuous_start_recovery=self.continuous_start_recovery, fusion_stride=self.task['sensor']['pixel_stride'])\n"
        "        audit['residual_proposals'] = residual_audit\n"
        '        self._navigation_proposal = audit\n        return batch, features'),
      'training/racer_rmappo/region_policy.py':(
        '        hits=first_unknown_cells(snapshot,pose,camera)\n',
        "        hits=first_unknown_cells(snapshot,pose,camera)\n"
        "        if pose.source=='task_residual_view':\n"
        "            hits=set(hits)|{c for c in first_unknown_cells(snapshot,pose,camera,stride=8) if region_mask[c]}\n"),
      'training/scripts/diagnose_isaac_native_planner.py':(
        "('task_completion','task_navigation','exploration_reward'",
        "('residual_views','task_completion','task_navigation','exploration_reward'")}
    for rel,(old,new) in replacements.items():
        path=prepared/rel;value=path.read_text()
        if value.count(old)!=1:raise ValueError('integration anchor mismatch: '+rel)
        path.write_text(value.replace(old,new))
    # Camera-specific evaluation protocol; do not silently mislabel a future
    # fusion stride as a validated match to this experimental feature encoder.
    import yaml
    task=yaml.safe_load((prepared/'configs/exploration_v5_task_completion.yaml').read_text())
    assert task['sensor']['pixel_stride']==8
    frozen=output/'frozen/training';frozen.parent.mkdir();prepared.rename(frozen)
    hashes={str(p.relative_to(frozen)):sha(p) for p in frozen.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')}
    changed=[p for p,h in hashes.items() if original_hashes.get(p)!=h]
    assert set(changed)=={module,*replacements}
    save(output/'frozen_sources.json',hashes)
    save(output/'protocol.json',dict(scope=__doc__,baseline=str(baseline),source_root=str(frozen),
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),cases=['rule','ppo_19968'],
        changed_files=changed,candidate_slots=64,max_residual_slots=8,max_unresolved_task_cells=8,
        decision_limit=120,new_training_steps=0,map_reward_safety_unchanged=True,
        production_collector_unchanged=True,archived_baseline_used=True,
        caveat='Single-scene prototype; observation changes are intentional, not evidence of learning improvement.'))
    return frozen,checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    baseline=a.baseline.resolve();out=a.output.resolve()
    if not (out/'protocol.json').exists():frozen,checkpoint=prepare(baseline,out)
    else:
        protocol=json.loads((out/'protocol.json').read_text());frozen=Path(protocol['source_root']);checkpoint=Path(protocol['checkpoint'])
        if (out/'status.json').exists():raise ValueError('do not rerun started diagnostics')
        assert sha(checkpoint)==protocol['checkpoint_sha256']
        assert all(sha(frozen/p)==h for p,h in json.loads((out/'frozen_sources.json').read_text()).items())
    if a.prepare_only:return
    if shutil.disk_usage(out).free<8*1024**3:raise RuntimeError('disk reserve reached')
    state=dict(stage='starting',driver_pid=os.getpid(),active_native_jobs=False,new_training_steps=0,results=[])
    save(out/'status.json',state)
    try:
        for name in ('rule','ppo_19968'):
            if (out/'STOP_AFTER_CASE').exists():
                state['stage']='stopped_at_case_boundary';save(out/'status.json',state);return
            directory=out/name
            command=[sys.executable,'-u',str(frozen/'training/scripts/diagnose_isaac_native_planner.py'),
                '--headless','--case','candidate_compare','--comparison-policy','rule' if name=='rule' else 'ppo',
                '--config',str(frozen/'configs/exploration_v5_task_completion_isaac.yaml'),
                '--task-config',str(frozen/'configs/exploration_v5_task_completion.yaml'),
                '--vehicle-config',str(frozen/'configs/exploration_v3_vehicle.yaml'),'--record-depth','--output',str(directory)]
            if name!='rule':command+=['--checkpoint',str(checkpoint)]
            save(out/(name+'_command.json'),command)
            with (out/(name+'.log')).open('w') as log:
                child=subprocess.Popen(command,cwd=frozen,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage='native_evaluation',case=name,native_pid=child.pid,active_native_jobs=True);save(out/'status.json',state)
                code=child.wait()
            execution=dict(exit_code=code,native_shutdown_returned='ISAAC_NATIVE_SHUTDOWN_RETURNED' in (out/(name+'.log')).read_text(errors='replace'))
            save(out/(name+'_execution.json'),execution);state.update(stage='auditing',active_native_jobs=False);save(out/'status.json',state)
            if code or not execution['native_shutdown_returned']:raise RuntimeError('native diagnostic failed; stop remaining cases')
            audit=[sys.executable,str(frozen/'training/scripts/audit_candidate_evaluation.py'),str(directory),'--source-root',str(frozen)]
            if name!='rule':audit+=['--checkpoint',str(checkpoint)]
            with (out/(name+'_audit.log')).open('w') as log:
                audit_code=subprocess.run(audit,cwd=frozen,stdout=log,stderr=subprocess.STDOUT).returncode
            report=json.loads((directory/'report.json').read_text())
            state['results'].append(dict(case=name,**execution,audit_exit_code=audit_code,
                summary=report.get('comparison_summary'),final_completion=report['task_completion_checks'][-1]))
            save(out/'status.json',state)
            if audit_code:raise RuntimeError('independent audit failed; stop remaining cases')
        state.update(stage='evaluation_complete',all_native_and_audits_passed=True);save(out/'status.json',state)
    except BaseException:
        state.update(stage='review_required',error=traceback.format_exc());save(out/'status.json',state);raise


if __name__=='__main__':main()
