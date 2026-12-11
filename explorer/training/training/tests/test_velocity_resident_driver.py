"""Coordinator integration with explicit subprocess doubles, not simulator data."""
import importlib.util
import json
from pathlib import Path
import sys

import torch
import yaml
import pytest

from racer_rmappo.velocity_evaluation_pause import atomic_json
from racer_rmappo.velocity_long_run import single_mission_result
from test_velocity_volume95_fresh import CONFIG, ROOT


@pytest.mark.parametrize('skip_successful_baseline,baseline_success,total_updates,interval,skip_initial', [
    (False,True,40,20,False),(True,True,40,20,False),(True,False,40,20,False),
    (False,True,700,30,True),
])
def test_periodic_evaluations_use_one_resident_training_process(
        tmp_path,monkeypatch,skip_successful_baseline,baseline_success,total_updates,interval,skip_initial):
    path=ROOT/'training/scripts/run_velocity_periodic_training.py'
    spec=importlib.util.spec_from_file_location('resident_driver_under_test',path)
    driver=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    output=tmp_path/'run'
    for name in driver.PROTOCOL_FILES:
        dest=output/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text('Unit-test protocol; subprocess results below are test doubles.\n')
    cfg=yaml.safe_load(CONFIG.read_text())
    cfg['ppo']['long_run_schedule']['total_updates']=total_updates
    cfg['training'].update(total_agent_transitions=48*3*256*total_updates,evaluation_render_trajectories=False,
                           checkpoint_interval_updates=interval,evaluation_interval_updates=interval)
    config=tmp_path/'experiment.yaml'
    config.write_text(yaml.safe_dump(cfg))
    snapshot=output/'source_snapshot'
    snapshot.mkdir()
    monkeypatch.setattr(driver,'freeze',lambda dest:snapshot)
    monkeypatch.setattr(driver,'source_matches',lambda dest:True)
    monkeypatch.setattr(driver.time,'sleep',lambda seconds:None)
    # Plot subprocesses are independent of this coordinator test.
    monkeypatch.setattr(driver.subprocess,'call',lambda *args,**kw:0)
    processes=[]

    class Process:
        def __init__(self,command,**kwargs):
            self.command=[str(v) for v in command]
            self.pid=100+len(processes)
            self.returncode=None
            self.completed=0
            processes.append(self)

        def option(self,key):
            return self.command[self.command.index(key)+1]

        def poll(self):
            if self.returncode is not None:
                return self.returncode
            if any(v.endswith('evaluate_velocity_exploration.py') for v in self.command):
                checkpoint=Path(self.option('--checkpoint'))
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
                coverage=.8 if saved['update_index']==0 and not baseline_success else .96
                mission=single_mission_result(coverage=coverage,home_coverage=[coverage]*3,
                    collision=False,out_of_bounds=False,timeout=coverage<.95,steps=1000,policy_hz=10,target=.95)
                report=dict(passed=True,checkpoint=str(checkpoint),checkpoint_update=saved['update_index'],
                    checkpoint_agent_transitions=saved['agent_transitions'],worlds=1,single_mission=True,
                    deterministic=True,coverage_metric='explorable_free_volume_v1',mission=mission,
                    metrics=dict(obstacle_collision_episodes=0,peer_collision_episodes=0,
                        mean_body_vx_mps=1.,information_gain=.1,reward=.1,geofence_blocked_fraction=0.,
                        minimum_rvo_peer_clearance_m=2.),
                    coverage_diagnostics=dict(final_measurement=dict(horizontal_whole_map_coverage=[.98],
                        false_free_fraction=[0.],observed_free_volume_m3=[960.],explorable_volume_m3=[1000.]),
                        samples=[dict(time_s=100.,whole_map_coverage=[.96])]))
                destination=Path(self.option('--output'))
                destination.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(destination,report)
                self.returncode=0
                return 0

            train=Path(self.option('--output-dir'))
            train.mkdir(exist_ok=True)
            sync=Path(self.option('--evaluation-handshake-dir'))
            sync.mkdir(exist_ok=True)
            if self.completed:
                response=sync/f'response_{self.completed:06d}.json'
                if not response.exists():
                    return None
                assert json.loads(response.read_text())['passed']
                (sync/'request.json').unlink()
            if self.completed==total_updates:
                checkpoint=train/'checkpoint_final.pt'
                torch.save(dict(update_index=total_updates,agent_transitions=total_updates*48*3*256),checkpoint)
                atomic_json(train/'completed.json',dict(passed=True,updates=total_updates,
                            agent_transitions=total_updates*48*3*256))
                self.returncode=0
                return 0
            self.completed=min(self.completed+interval,total_updates)
            checkpoint=train/f'checkpoint_{self.completed:06d}.pt'
            torch.save(dict(update_index=self.completed,agent_transitions=self.completed*48*3*256),checkpoint)
            with (train/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(update=self.completed,agent_transitions=self.completed*48*3*256))+'\n')
            if self.completed%interval==0:
                atomic_json(sync/'request.json',dict(update=self.completed,checkpoint=str(checkpoint)))
            else:
                # Final short tail is evaluated after the resident trainer exits.
                self.completed=total_updates
                checkpoint=train/'checkpoint_final.pt'
                torch.save(dict(update_index=total_updates,agent_transitions=total_updates*48*3*256),checkpoint)
                atomic_json(train/'completed.json',dict(passed=True,updates=total_updates,
                            agent_transitions=total_updates*48*3*256))
                self.returncode=0
                return 0
            return None

    monkeypatch.setattr(driver.subprocess,'Popen',Process)
    arguments=[str(path),'--config',str(config),'--fresh',
        '--output-dir',str(output),'--additional-updates',str(total_updates),'--evaluation-interval',str(interval),
        '--evaluation-layout-seeds','20261020']
    if skip_successful_baseline:
        arguments.append('--skip-training-if-baseline-success')
    if skip_initial:
        arguments.append('--skip-initial-evaluation')
    monkeypatch.setattr(sys,'argv',arguments)
    assert driver.main()==0
    training=[p for p in processes if any(v.endswith('train_velocity_exploration.py') for v in p.command)]
    skipped=skip_successful_baseline and baseline_success
    if skipped:
        assert not training
    else:
        assert len(training)==1 and training[0].completed==total_updates
        assert '--save-start-checkpoint' in training[0].command
    evaluations=[p for p in processes if any(v.endswith('evaluate_velocity_exploration.py') for v in p.command)]
    expected_updates=([0] if skipped else
                      ([] if skip_initial else [0])+list(range(interval,total_updates+1,interval))+
                      ([total_updates] if total_updates%interval else []))
    assert len(evaluations)==len(expected_updates)
    rows=[json.loads(line) for line in (output/'evaluation_metrics.jsonl').read_text().splitlines()]
    assert [r['long_run_update'] for r in rows]==expected_updates
    state=json.loads((output/'progress.json').read_text())
    assert state['status']=='completed'
    if skipped:
        assert state['phase']=='baseline_success_no_training'
        assert state['latest_global_update']==0
        assert state['latest_agent_transitions']==0
