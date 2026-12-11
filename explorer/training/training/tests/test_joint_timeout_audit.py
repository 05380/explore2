import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from audit_task_completion import external_joint_timeout
import pytest


@pytest.mark.parametrize('reason',['PEER_EPISODE_RESET_BARRIER','PEER_CONTROL_BARRIER'])
def test_external_timeout_requires_naturally_ending_distinct_peer(tmp_path,reason):
    own=tmp_path/'env_0';peer=tmp_path/'env_1';own.mkdir();peer.mkdir()
    root=dict(reset_mode='joint_on_any_episode_end',control_barrier_protocol='joint_control_boundary_v1',num_envs=2,reset_barriers=[dict(time_s=7.,sources=[1])])
    (tmp_path/'report.json').write_text(json.dumps(root))
    row=dict(truncation_reason=reason,barrier_sources=[1],end_time_s=7.)
    source=dict(task_config={'candidate_ppo':{'episode_steps':120}},transitions=[dict(end_time_s=7.,episode_id='peer',terminated=True,truncated=False,successful=True,failure=None)])
    path=peer/'report.json';path.write_text(json.dumps(source))
    assert external_joint_timeout(own,row)
    source['transitions'][0]['terminated']=False;source['transitions'][0]['successful']=False;path.write_text(json.dumps(source))
    assert not external_joint_timeout(own,row)
    source['transitions'][0]['truncated']=True;path.write_text(json.dumps(source))
    assert not external_joint_timeout(own,row)  # not at its natural 120-step limit
    source['task_config']['candidate_ppo']['episode_steps']=1;path.write_text(json.dumps(source))
    assert external_joint_timeout(own,row)
    row['barrier_sources']=[0]
    assert not external_joint_timeout(own,row)


def test_short_control_barrier_requires_protocol_and_cannot_use_another_truncated_peer(tmp_path):
    own=tmp_path/'env_0';peer=tmp_path/'env_1';own.mkdir();peer.mkdir()
    root=dict(reset_mode='joint_on_any_episode_end',num_envs=2,reset_barriers=[dict(time_s=.2,sources=[1])])
    parent=tmp_path/'report.json';parent.write_text(json.dumps(root))
    row=dict(truncation_reason='PEER_CONTROL_BARRIER',barrier_sources=[1],end_time_s=.2)
    source=dict(task_config={'candidate_ppo':{'episode_steps':1}},transitions=[dict(end_time_s=.2,episode_id='peer',terminated=True,truncated=False,successful=False,failure='NO_SAFE_BRAKE')])
    path=peer/'report.json';path.write_text(json.dumps(source))
    assert not external_joint_timeout(own,row)
    root['control_barrier_protocol']='joint_control_boundary_v1';parent.write_text(json.dumps(root))
    assert external_joint_timeout(own,row)
    source['transitions'][0].update(terminated=False,truncated=True,failure=None,truncation_reason='PEER_CONTROL_BARRIER');path.write_text(json.dumps(source))
    assert not external_joint_timeout(own,row)
