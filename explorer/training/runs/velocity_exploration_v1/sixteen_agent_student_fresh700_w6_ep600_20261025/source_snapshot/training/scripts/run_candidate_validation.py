#!/usr/bin/env python3
"""Prepare or execute a fixed, read-only checkpoint validation suite in Isaac."""
import argparse,concurrent.futures,copy,hashlib,json,os,shutil,signal,subprocess,sys,threading,time
from pathlib import Path
import yaml
from candidate_validation_suite import make_task
ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(suite_path,output):
    spec=yaml.safe_load(suite_path.read_text());base_path=(suite_path.parent/spec['base_task']).resolve();base=yaml.safe_load(base_path.read_text())
    if spec['schema']!='c1a_validation_suite_v1' or len(spec['cases'])!=5 or len({c['id'] for c in spec['cases']})!=5:raise ValueError('five distinct frozen cases required')
    if base['candidate_ppo']['episode_steps']!=spec['steps'] or base['comparison']['steps']!=spec['steps']:raise ValueError('budget mismatch')
    parent=(suite_path.parent/spec['parent_run']).resolve();previous=json.loads((parent/'verification.json').read_text());assert previous['passed']
    old_manifest=json.loads((parent/'source_manifest.json').read_text())
    changes=[p for p,h in old_manifest.items() if p.endswith('.py') and digest(ROOT/p)!=h]
    if changes:raise ValueError('runtime changed since parent: '+str(changes))
    output.mkdir(parents=True,exist_ok=False);frozen=output/'frozen/training';(frozen/'training').mkdir(parents=True)
    for name in ['racer_rmappo','scripts']:
        shutil.copytree(ROOT/'training'/name,frozen/'training'/name,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',frozen/'configs');(frozen/'third_party').symlink_to((ROOT/'third_party').resolve(),target_is_directory=True)
    shutil.copy2(suite_path,output/'suite.yaml');shutil.copy2(Path(__file__),output/'driver.py')
    checkpoints={}
    for name,path in spec['checkpoints'].items():
        source=(suite_path.parent/path).resolve();target=output/(name+'_policy.pt');shutil.copy2(source,target)
        checkpoints[name]=dict(source=str(source),file=target.name,sha256=digest(target))
    planned=[]
    for case in spec['cases']:
        for mode in ['greedy','categorical']:
            task=make_task(base,case,mode=mode,seed=spec['sampling_seed']);filename=f"c1_validation_{case['id']}_{mode}.yaml"
            (frozen/'configs'/filename).write_text(yaml.safe_dump(task,sort_keys=False))
        for variant in ['rule','before_greedy','after_greedy','before_sampled','after_sampled']:
            mode='categorical' if variant.endswith('sampled') else 'greedy'
            checkpoint=None if variant=='rule' else variant.split('_')[0]
            planned.append(dict(case=case['id'],variant=variant,name=case['id']+'__'+variant,checkpoint=checkpoint,config=f"c1_validation_{case['id']}_{mode}.yaml"))
    manifest={str(p.relative_to(frozen)):digest(p) for folder in ['training/racer_rmappo','training/scripts','configs'] for p in sorted((frozen/folder).rglob('*')) if p.is_file()}
    (output/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    protocol=dict(schema='c1_validation_protocol_v1',created_unix_s=time.time(),parent=str(parent),suite=spec,
        base_task=base,base_task_sha256=digest(base_path),suite_sha256=digest(output/'suite.yaml'),checkpoints=checkpoints,planned=planned,
        runtime_changes_from_parent=changes,training_steps=0,source_manifest_sha256=digest(output/'source_manifest.json'),
        failure_policy='Native/audit failure stops the suite; competence failure is preserved and never causes case replacement.')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),runs=len(planned),steps_each=spec['steps'],runtime_changes=changes),indent=2))


def execute(root):
    protocol=json.loads((root/'protocol.json').read_text());spec=protocol['suite'];frozen=root/'frozen/training'
    assert digest(root/'suite.yaml')==protocol['suite_sha256']
    assert digest(root/'source_manifest.json')==protocol['source_manifest_sha256']
    assert all(digest(frozen/p)==h for p,h in json.loads((root/'source_manifest.json').read_text()).items())
    assert all(digest(root/c['file'])==c['sha256'] for c in protocol['checkpoints'].values())
    if (root/'driver_status.json').exists():raise ValueError('existing run status; do not overwrite or silently rerun suite')
    lock=threading.RLock();stop=threading.Event();active={};state=dict(status='rule_feasibility',pid=os.getpid(),stages=[],completed_cases=0,expected_cases=len(protocol['planned']))
    def save():
        with lock:
            dest=root/'driver_status.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(dest)
    def cleanup():
        stop.set()
        with lock:remaining=list(active.values())
        for process in remaining:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for process in remaining:
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
    def command(name,cmd):
        if stop.is_set():raise RuntimeError('suite stopped')
        if shutil.disk_usage(root).free<spec['minimum_free_gib']*1024**3:raise RuntimeError('minimum free disk threshold')
        with (root/(name+'.log')).open('w') as log:
            with lock:
                if stop.is_set():raise RuntimeError('suite stopped')
                p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);active[p.pid]=p
                row=dict(name=name,status='running',pid=p.pid,command=cmd,start_monotonic_s=time.monotonic());state['stages'].append(row);save()
            print('START',name,p.pid,flush=True)
            code=p.wait(timeout=1800)
            with lock:
                active.pop(p.pid,None);row.update(status='complete',exit_code=code,wall_s=time.monotonic()-row['start_monotonic_s']);save()
            print('EXIT',name,code,flush=True)
            if code:stop.set();raise RuntimeError(name+' failed: '+str(code))
    def evaluate(case):
        name=case['name'];checkpoint=None if case['checkpoint'] is None else root/protocol['checkpoints'][case['checkpoint']]['file']
        cmd=[sys.executable,'-u',str(frozen/'training/scripts/diagnose_isaac_native_planner.py'),'--headless','--case','candidate_compare','--comparison-policy','rule' if checkpoint is None else 'ppo','--task-config',str(frozen/'configs'/case['config']),'--record-depth','--output',str(root/name)]
        if checkpoint is not None:cmd.extend(['--checkpoint',str(checkpoint)])
        command(name,cmd)
        cmd=[sys.executable,str(frozen/'training/scripts/audit_candidate_evaluation.py'),str(root/name),'--source-root',str(frozen)]
        if checkpoint is not None:cmd.extend(['--checkpoint',str(checkpoint)])
        command(name+'_audit',cmd)
        with lock:state['completed_cases']+=1;save()
    save();pool=concurrent.futures.ThreadPoolExecutor(max_workers=spec['max_parallel_native'])
    try:
        for phase in ['rule_feasibility','matched_policy_evaluations']:
            with lock:state['status']=phase;save()
            cases=[c for c in protocol['planned'] if (c['variant']=='rule')==(phase=='rule_feasibility')]
            futures=[pool.submit(evaluate,c) for c in cases]
            for future in concurrent.futures.as_completed(futures):future.result()
        with lock:state['status']='complete';save()
    except BaseException as exc:
        with lock:state.update(status='failed',error=repr(exc));save()
        cleanup();raise
    finally:pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--run',type=Path);args=parser.parse_args()
    if args.prepare and args.output and not args.run:prepare(args.prepare.resolve(),args.output.resolve())
    elif args.run and not args.prepare and not args.output:execute(args.run.resolve())
    else:parser.error('use --prepare SUITE --output NEW_ROOT or --run ROOT')
