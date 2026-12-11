"""Check resource dependency ordering and frozen preparation without Isaac."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
import yaml

ROOT=Path(__file__).parents[2]
SPEC=importlib.util.spec_from_file_location('outdoor_bridge',ROOT/'training/scripts/run_outdoor_bridge.py')
bridge=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(bridge)


def test_dependency_never_runs_before_completed_parent_exits():
    identity=bridge.process_identity(os.getpid())
    assert identity and identity['pid']==os.getpid() and identity['start_ticks']>0
    assert not bridge.dependency_ready({'status':'training'},identity,identity)
    assert not bridge.dependency_ready({'status':'complete'},identity,identity)
    assert bridge.dependency_ready({'status':'complete'},identity,None)
    with pytest.raises(RuntimeError,match='failed'):
        bridge.dependency_ready({'status':'failed'},identity,None)
    with pytest.raises(RuntimeError,match='disappeared'):
        bridge.dependency_ready({'status':'training'},identity,None)
    reused=dict(identity,start_ticks=identity['start_ticks']+1)
    with pytest.raises(RuntimeError,match='PID'):
        bridge.dependency_ready({'status':'training'},identity,reused)


def test_prepare_freezes_eight_cases_and_driver_imports_without_workspace_pythonpath(tmp_path,monkeypatch):
    parent=tmp_path/'parent';base=parent/'frozen/training';(base/'configs').mkdir(parents=True)
    (base/'training/scripts').mkdir(parents=True);(base/'training/racer_rmappo').mkdir()
    for name,source in [('outward_potential_categorical.yaml','exploration_v3_c1b_outward_potential.yaml'),('isaac_single.yaml','isaac_single.yaml')]:
        (base/'configs'/name).write_bytes((ROOT/'configs'/source).read_bytes())
    bridge.write(parent/'driver_status.json',dict(status='training',pid=os.getpid()))
    bridge.write(parent/'protocol.json',dict(test_fixture=True,source_checkpoint_steps=3072))
    bridge.write(parent/'source_manifest.json',{str(p.relative_to(base)):bridge.digest(p) for p in (base/'configs').iterdir()})
    (parent/'initial_weights.pt').write_bytes(b'not-a-model-no-native-execution-in-this-test')
    for policy in ('ppo','rule'):
        control=parent/f'pilot_{policy}';control.mkdir()
        bridge.write(control/'report.json',dict(test_fixture=True))
        bridge.write(control/'evaluation_gate.json',dict(passed=True,report_sha256=bridge.digest(control/'report.json')))
    monkeypatch.setattr(bridge.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*2**30))
    output=tmp_path/'suite';bridge.prepare(output,parent)
    p=json.loads((output/'protocol.json').read_text())
    assert len(p['cases'])==8 and p['policy_updates']==0
    assert p['initial_checkpoint_steps']==3072
    assert p['checkpoint_sha256']==bridge.digest(parent/'initial_weights.pt')
    assert not (output/'status.json').exists() and not (output/'.queue.lock').exists()
    for case in p['cases']:
        task=yaml.safe_load((output/'frozen/training'/case['task_config']).read_text())
        assert task['comparison']['network_action_mode']==('greedy' if case['policy']=='rule' else 'categorical')
        assert task['comparison']['action_sampling_seed']==29
        assert task['comparison']['steps']==360 and 'rule_guidance' not in task['candidate_ppo']
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'}
    result=subprocess.run([sys.executable,str(output/'driver.py'),'--help'],cwd=tmp_path,env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    # Fail before creating a queue or running a child if the frozen checkpoint changes.
    (output/'initial_weights.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint'):bridge.execute(output)
    assert not (output/'.queue.lock').exists()
