import hashlib,importlib.util,json,os,subprocess
from pathlib import Path
import pytest
import torch

scripts=Path(__file__).parents[1]/'scripts'
def load(name):
    spec=importlib.util.spec_from_file_location(name,scripts/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
driver=load('resume_residual_epoch_pilot');original=load('run_residual_epoch_review')


def test_plot_child_ignores_incompatible_python_packages(tmp_path):
    poison=tmp_path/'wrong_packages';package=poison/'matplotlib';package.mkdir(parents=True)
    (package/'__init__.py').write_text("raise RuntimeError('Isaac plotting package must not be imported')\n")
    env=os.environ.copy();env.update(PYTHONPATH=str(poison),PYTHONHOME=str(poison))
    command=driver.isolated_plot_command(['/home/lww4090/anaconda3/bin/python3','-c',
        'import os,matplotlib; print(matplotlib.__file__); print(os.environ.get("PYTHONPATH"))',str(tmp_path)])
    result=subprocess.run(command,env=env,capture_output=True,text=True,check=True)
    assert str(poison) not in result.stdout and result.stdout.strip().endswith('None')
    assert env['PYTHONPATH']==str(poison) and env['PYTHONHOME']==str(poison)


def test_plot_environment_does_not_change_native_parent(monkeypatch,tmp_path):
    for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):monkeypatch.setenv(key,'native-value')
    env=original.plotting_environment(tmp_path)
    for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):
        assert key not in env and os.environ[key]=='native-value'


def evidence(root):
    d=root/'epochs4/segment_000';d.mkdir(parents=True)
    report=dict(passed=True,completed_samples=3072,initial_train_steps=19968,
        epoch_benchmark=dict(parent_sha256='parent',epochs=4),initial_parameter_sha256='initial')
    (d/'report.json').write_text(json.dumps(report))
    audit=dict(passed=True,total_samples=3072,native_ppo_updates=4,report_sha256=hashlib.sha256((d/'report.json').read_bytes()).hexdigest())
    (d/'vector_ppo_audit.json').write_text(json.dumps(audit))
    (d/'execution.json').write_text(json.dumps(dict(exit_code=0,native_shutdown_returned=True)))
    torch.save(dict(train_steps=23040,native_vector_state=dict(contract=dict(epoch_benchmark='epochs4vs6_residual_v1',
        task_config=dict(candidate_ppo=dict(epochs=4))))),d/'checkpoint_4.pt')
    (d/'training_progress.jsonl').write_text('\n'.join(json.dumps(dict(completed_samples=x,initial_train_steps=19968,
        mean_reward=0.,latest_update={})) for x in (768,1536,2304,3072)))
    return d


def test_completed_arm_reused_without_training(tmp_path):
    evidence(tmp_path);r=driver.completed_arm(tmp_path,4,'parent')
    assert r['samples']==3072 and r['updates']==4 and r['passed']


@pytest.mark.parametrize('problem',('stale_report','failed_audit','partial_audit','wrong_parent','wrong_step','missing_update'))
def test_bad_recovery_evidence_rejected(tmp_path,problem):
    d=evidence(tmp_path)
    if problem=='stale_report':(d/'report.json').write_text((d/'report.json').read_text()+' ')
    elif problem in ('failed_audit','partial_audit'):
        p=d/'vector_ppo_audit.json';a=json.loads(p.read_text());a['passed' if problem=='failed_audit' else 'total_samples']=False if problem=='failed_audit' else 2304;p.write_text(json.dumps(a))
    elif problem=='wrong_step':
        p=d/'checkpoint_4.pt';m=torch.load(p,weights_only=True);m['train_steps']=22272;torch.save(m,p)
    elif problem=='missing_update':
        p=d/'training_progress.jsonl';p.write_text('\n'.join(p.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError):driver.completed_arm(tmp_path,4,'wrong' if problem=='wrong_parent' else 'parent')
