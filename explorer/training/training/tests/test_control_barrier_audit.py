import copy
import pytest
from audit_vector_candidate_ppo import audit_control_barriers


def evidence():
    root=dict(config=dict(sim=dict(physics_dt=1/120),control=dict(physics_steps_per_action=6)),reset_count=1,
        metrics=dict(physics_timing=dict(physics_steps=30,reset_sync_physics_steps=6)))
    worlds=[]
    for i in range(4):
        ep=f'world{i}'
        transition=dict(episode_id=ep,start_time_s=0.,end_time_s=.2,elapsed_s=.2,
            terminated=i==3,truncated=i!=3,successful=False,failure='NO_SAFE_BRAKE' if i==3 else None,
            reward_components=dict(terminal_failure=-10. if i==3 else 0.))
        trace=[dict(episode_id=ep,time_s=(j+1)*.05,substeps=[dict(time_s=(j*6+k+1)/120) for k in range(6)],
            finite=True,collision=False,out_of_bounds=False) for j in range(4)]
        plans=[dict(kind='BRAKE',episode_id=ep,rejected_at_time_s=.2,trajectory=None,certificate=dict(passed=False))] if i==3 else []
        worlds.append(dict(transitions=[transition],trace=trace,plans=plans,checks=dict(obstacle_gap=True,no_safety_abort=i!=3)))
    return root,worlds


def test_counts_shared_controls_once_and_keeps_failure_explicit():
    root,worlds=evidence();assert audit_control_barriers(root,worlds)['passed']


@pytest.mark.parametrize('damage',['padding','missing_control','extra_tick','missing_rejection','collision','bad_substep_time','nonterminal_short','wrong_world_time'])
def test_audit_rejects_fabricated_duration_or_hidden_failures(damage):
    root,worlds=evidence()
    if damage=='padding':worlds[0]['transitions'][0]['elapsed_s']=1.
    elif damage=='missing_control':worlds[1]['trace'].pop()
    elif damage=='extra_tick':root['metrics']['physics_timing']['physics_steps']+=1
    elif damage=='missing_rejection':worlds[3]['plans']=[]
    elif damage=='collision':worlds[3]['trace'][-1]['collision']=True
    elif damage=='bad_substep_time':worlds[0]['trace'][0]['substeps'][2]['time_s']+=.01
    elif damage=='nonterminal_short':worlds[0]['transitions'][0]['truncated']=False
    else:worlds[1]['transitions'][0]['start_time_s']=.01
    assert not audit_control_barriers(root,worlds)['passed']
