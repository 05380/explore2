import fcntl
import json
import os
from pathlib import Path
import sys

import pytest

from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
from racer_rmappo.evaluation_startup import (NativeChildFailure,retryable_startup_failure,
    run_evaluation_with_startup_retry,startup_retry_settings)


def environment(monkeypatch):
    monkeypatch.delenv('RACER_ISAAC_CACHE_SEED',raising=False)
    for key in ('XDG_CACHE_HOME','CUDA_CACHE_PATH','__GL_SHADER_DISK_CACHE_PATH'):
        monkeypatch.setenv(key,'/tmp/test_previous_cache')


def test_private_portable_paths_and_native_args_are_ready_before_factory(tmp_path,monkeypatch):
    environment(monkeypatch);monkeypatch.setattr(sys,'argv',['evaluate.py','--steps','5'])
    home=os.environ.get('HOME');created=[]
    def factory(settings):
        root=Path(sys.argv[sys.argv.index('--portable-root')+1]);created.append(root)
        assert Path(os.environ['XDG_CACHE_HOME']).is_relative_to(root)
        assert Path(os.environ['CUDA_CACHE_PATH']).is_relative_to(root)
        assert settings['headless'] and not settings['multi_gpu']
        return object()
    def resolve(token):return str(created[0]/token[2:-1])
    app=create_isolated_simulation_app(tmp_path/'runtime',role='evaluation',app_factory=factory,
        token_resolver=resolve,lock_path=tmp_path/'lock')
    assert app is not None and sys.argv==['evaluate.py','--steps','5'] and os.environ.get('HOME')==home
    receipt=json.loads((created[0]/'startup.json').read_text())
    assert receipt['status']=='ready' and Path(receipt['tokens']['cache']).is_relative_to(created[0])


def test_exception_restores_argv_releases_lock_and_records_failed_start(tmp_path,monkeypatch):
    environment(monkeypatch);monkeypatch.setattr(sys,'argv',['train.py'])
    def fail(_):raise RuntimeError('native startup test double')
    with pytest.raises(RuntimeError,match='test double'):
        create_isolated_simulation_app(tmp_path/'runtime',role='train',app_factory=fail,lock_path=tmp_path/'lock')
    assert sys.argv==['train.py']
    receipt=json.loads(next((tmp_path/'runtime').glob('*/startup.json')).read_text())
    assert receipt['status']=='failed'
    with (tmp_path/'lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_external_startup_lock_has_finite_timeout(tmp_path,monkeypatch):
    environment(monkeypatch)
    with (tmp_path/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with pytest.raises(TimeoutError,match='startup lock'):
            create_isolated_simulation_app(tmp_path/'runtime',role='evaluation',app_factory=lambda _:None,
                lock_path=tmp_path/'lock',lock_timeout_seconds=.01)


def test_shared_cache_token_is_rejected_instead_of_claiming_isolation(tmp_path,monkeypatch):
    environment(monkeypatch)
    with pytest.raises(RuntimeError,match='escaped the private runtime'):
        create_isolated_simulation_app(tmp_path/'runtime',role='evaluation',app_factory=lambda _:object(),
            token_resolver=lambda _:str(tmp_path/'shared'),lock_path=tmp_path/'lock')


def test_warm_seed_is_copied_and_never_shared_mutably(tmp_path,monkeypatch):
    environment(monkeypatch);seed=tmp_path/'seed';(seed/'cache').mkdir(parents=True)
    (seed/'cache/shader.bin').write_bytes(b'verified-closed-cache')
    (seed/'seed_manifest.json').write_text('{"healthy_closed_runtime": true}')
    monkeypatch.setenv('RACER_ISAAC_CACHE_SEED',str(seed));root=tmp_path/'runtime'/f'evaluation_pid_{os.getpid()}'
    create_isolated_simulation_app(tmp_path/'runtime',role='evaluation',app_factory=lambda _:object(),
        token_resolver=lambda name:str(root/name[2:-1]),lock_path=tmp_path/'lock')
    (root/'cache/shader.bin').write_bytes(b'process-local-update')
    assert (seed/'cache/shader.bin').read_bytes()==b'verified-closed-cache'
    cold=tmp_path/'cold'/f'evaluation_pid_{os.getpid()}'
    create_isolated_simulation_app(tmp_path/'cold',role='evaluation',use_cache_seed=False,
        app_factory=lambda _:object(),token_resolver=lambda name:str(cold/name[2:-1]),lock_path=tmp_path/'lock')
    assert not (cold/'cache/shader.bin').exists()


def test_only_failed_startup_is_retried_and_partial_artifacts_are_preserved(tmp_path):
    dest=tmp_path/'map.json';calls=[];events=[]
    def child(name,command):
        calls.append(name)
        if len(calls)==1:
            dest.write_text('{"passed": false}')
            dest.with_suffix('.maps.npz').write_bytes(b'unit-test partial artifact')
            log=tmp_path/(name+'.log');log.write_text('ISAAC_PROCESS_STARTING\nERROR_DEVICE_LOST\nFatal Python error: Segmentation fault')
            raise NativeChildFailure(name,-11,log)
        assert '--cold-runtime-cache' in command
        dest.write_text('{"passed": true}')
    assert run_evaluation_with_startup_retry(child,'eval_u30',["unit-test"],dest,retry_seconds=0,on_retry=events.append)==2
    assert calls==['eval_u30','eval_u30_retry02'] and len(events)==1
    assert len(events[0]['archived'])==2 and all(Path(p).exists() for p in events[0]['archived'])
    assert json.loads(dest.read_text())['passed']


@pytest.mark.parametrize('returncode,log',[(-11,'ISAAC_PROCESS_READY\nERROR_DEVICE_LOST'),
    (-11,'Simulation App Startup Complete\nFatal Python error: Segmentation fault'),
    (2,'ValueError: invalid config'),(-9,'out of memory'),(-11,'policy inference crash')])
def test_no_reroll_of_running_mission_or_nonstartup_failure(tmp_path,returncode,log):
    path=tmp_path/'error.log';path.write_text(log);calls=[]
    def child(name,command):calls.append(name);raise NativeChildFailure(name,returncode,path)
    with pytest.raises(NativeChildFailure):
        run_evaluation_with_startup_retry(child,'eval',["unit-test"],tmp_path/'map.json',retry_seconds=0)
    assert len(calls)==1


def test_completed_report_is_never_discarded_for_retry(tmp_path):
    dest=tmp_path/'map.json';dest.write_text('{"passed": true}')
    log=tmp_path/'error.log';log.write_text('ERROR_DEVICE_LOST');calls=[]
    def child(name,command):calls.append(name);raise NativeChildFailure(name,-11,log)
    with pytest.raises(NativeChildFailure):
        run_evaluation_with_startup_retry(child,'eval',["unit-test"],dest,retry_seconds=0)
    assert len(calls)==1 and json.loads(dest.read_text())['passed']


def test_retries_are_bounded_and_config_errors_fail_before_launch(tmp_path):
    log=tmp_path/'error.log';log.write_text('ERROR_DEVICE_LOST');calls=[]
    def child(name,command):calls.append(name);raise NativeChildFailure(name,-11,log)
    with pytest.raises(NativeChildFailure):
        run_evaluation_with_startup_retry(child,'eval',["unit-test"],tmp_path/'map.json',attempts=2,retry_seconds=0)
    assert len(calls)==2
    for config in ({'evaluation_startup_attempts':4},{'evaluation_startup_attempts':2.5},
                   {'evaluation_startup_retry_seconds':float('nan')},{'evaluation_startup_retry_seconds':-1}):
        with pytest.raises(ValueError):startup_retry_settings(config)
