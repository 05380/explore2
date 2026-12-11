from concurrent.futures import ThreadPoolExecutor
import json
import time
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.velocity_evaluation_pause import PeriodicEvaluationPause, atomic_json


@pytest.mark.parametrize('tamper',[False,True])
def test_pause_preserves_episode_map_and_hidden_state_or_fails_explicitly(tmp_path,monkeypatch,tamper):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    backend=SimpleNamespace(
        probe=SimpleNamespace(state=lambda **kw:torch.tensor([1.,2.,3.]),
            timing=SimpleNamespace(snapshot=lambda:(100,1.,100,100)),controller=None),
        mapper=SimpleNamespace(state=torch.tensor([1,0,-1])),
        episodes=SimpleNamespace(steps=torch.tensor([5120,7600])),
        previous_action=torch.ones(2,3,4),control_steps=9000)
    sampler=(torch.ones(2,3,256),torch.tensor([False,False]))
    pause=PeriodicEvaluationPause(tmp_path,backend,poll_seconds=.005)

    def coordinator():
        until=time.monotonic()+5
        while not (tmp_path/'request.json').exists():
            if time.monotonic()>until:
                raise TimeoutError('no request')
            time.sleep(.005)
        request=json.loads((tmp_path/'request.json').read_text())
        assert request['update']==20
        if tamper:
            backend.episodes.steps[0]=0
        atomic_json(tmp_path/'response_000020.json',{'passed':True})

    with ThreadPoolExecutor() as pool:
        future=pool.submit(coordinator)
        if tamper:
            with pytest.raises(RuntimeError,match='state changed'):
                pause(tmp_path/'checkpoint.pt',20,sampler)
        else:
            assert pause(tmp_path/'checkpoint.pt',20,sampler)
            assert backend.episodes.steps.tolist()==[5120,7600]
        future.result()
    receipt=json.loads((tmp_path/'receipt_000020.json').read_text())
    assert receipt['unchanged']==(not tamper)


def test_nonpersistent_pid_buffers_are_included_in_pause_audit(tmp_path,monkeypatch):
    from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    controller=torch.nn.Module()
    controller.inner=torch.nn.Module()
    controller.inner.pid=torch.nn.Module()
    controller.inner.pid.register_buffer('integral',torch.zeros(2,3,3),persistent=False)
    backend=SimpleNamespace(probe=SimpleNamespace(controller=controller,
        state=lambda **kw:torch.zeros(2,3,13),timing=SimpleNamespace(snapshot=lambda:(1,.1,1,1))))
    first=pause_fingerprint(backend,())
    controller.inner.pid.integral[0]=1
    second=pause_fingerprint(backend,())
    assert first['controller_buffers']!=second['controller_buffers']
    assert controller.state_dict()=={}


def test_partial_lidar_scan_and_age_are_included_in_pause_audit(monkeypatch):
    from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    sensor=SimpleNamespace(ticks=torch.tensor([7]),ranges=torch.ones(1,2,20),fresh=torch.tensor([False]))
    backend=SimpleNamespace(probe=SimpleNamespace(depth=sensor,
        state=lambda **kw:torch.zeros(1,2,13),timing=SimpleNamespace(snapshot=lambda:(7,.05,7,7))),
        sensor_age=torch.tensor([.04]))
    a=pause_fingerprint(backend,())
    sensor.ranges[0,0,3]=2
    b=pause_fingerprint(backend,())
    assert a['sensor_buffers'] != b['sensor_buffers']
    backend.sensor_age[0]=.08
    c=pause_fingerprint(backend,())
    assert b['backend'] != c['backend']
