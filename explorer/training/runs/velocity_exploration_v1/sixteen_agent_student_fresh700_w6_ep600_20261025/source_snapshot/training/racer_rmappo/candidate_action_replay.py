"""Causal action-prefix regression in real Isaac; never PPO training or a teacher.

Replay only predeclared POSE/CONTINUE/WAIT actions through frozen valid slots.
After the prefix, a declared diagnostic selector requests one recovery goal.
No recorded map, scene truth, teleport, or direct control command is used.
"""
from dataclasses import asdict
import json,math
import numpy as np
from .candidate_ppo import candidate_components,_audit_physics
from .exploration_planning import routing_start
from .native_trajectory import ObservedMapGeometry


def select_recorded_action(observation,request):
    mask=observation.tensors['action_mask'];kind=request['requested']
    if kind in ('WAIT','CONTINUE'):
        index=len(mask)-(1 if kind=='WAIT' else 2)
        if not mask[index]:raise ValueError('recorded action is masked in current observation')
        return index
    if kind!='POSE':raise ValueError('unknown replay request')
    pose=request['pose']
    choices=[i for i,p in enumerate(observation.batch.slots) if p is not None and mask[i]
        and math.dist(p.position_m,pose['position_m'])<1e-6
        and abs(math.atan2(math.sin(p.yaw_rad-pose['yaw_rad']),math.cos(p.yaw_rad-pose['yaw_rad'])))<1e-6]
    if not choices:raise ValueError('recorded pose absent from current unmasked slots')
    return choices[0]


def run_candidate_action_replay(probe,cfg,task,mapper,capture,report,limits,output):
    options=task['candidate_action_replay'];prefix=options['prefix'];steps=options['max_decisions']
    fixed=options.get('mode')=='fixed_sequence'
    if not prefix or (len(prefix)!=steps if fixed else not len(prefix)<=options['select_recovery_after_decisions']<steps):
        raise ValueError('invalid replay budget')
    if steps!=task['candidate_ppo']['episode_steps']:raise ValueError('full single episode required')
    env_class,_=candidate_components(task)
    env=env_class(probe,task,mapper,capture,limits,camera=cfg['camera'],
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=report,phase='eval')
    report.update(policy='recorded_action_prefix_diagnostic',ppo_connected=False,diagnostic_only=True,
        pass_scope='real-flight routing-start recovery; not learning or exploration success',
        exploration_success_demonstrated=False,replay_records=[])
    observation=env.observe();initial=env.state['position_m'];observations=[];actions=[];resumed=None
    for step in range(steps):
        intervention=options.get('braking_intervention')
        if intervention is not None and step==intervention['after_decisions']:
            env.pc=dict(env.pc,braking_acceleration_fraction=intervention['acceleration_fraction'])
            report['diagnostic_intervention']=dict(intervention,time_s=env.now,scope='causal regression only; not a policy or training teacher')
        snap=mapper.snapshot();position=env.state['position_m'];cell=snap.spec.index(position)
        root=routing_start(snap,env.safe,position,**env.routing_kwargs)
        row=dict(step=step,time_s=env.now,map_revision=snap.revision,position_m=position,cell=cell,
            whole_cell_safe=bool(env.safe[cell]),root=root,
            point_clearance_m=ObservedMapGeometry(snap).clearance(position,env.clearance+.1),
            required_center_clearance_m=env.clearance,valid_pose_count=int(observation.tensors['action_mask'][:-2].sum()))
        if step<len(prefix):
            action=select_recorded_action(observation,prefix[step]);row['selector']='RECORDED_PREFIX'
        elif step<options['select_recovery_after_decisions']:
            action=observation.batch.wait_index;row['selector']='DECLARED_SETTLE_WAIT'
        elif resumed is None and row['valid_pose_count']:
            # Diagnostic only. Choose a normal available pose toward the initial
            # position so this gate tests execution rather than exploration gain.
            choices=[(math.dist(p.position_m,initial),i) for i,p in enumerate(observation.batch.slots)
                if p is not None and observation.tensors['action_mask'][i] and math.dist(p.position_m,position)>.35]
            if not choices:raise ValueError('no separated recovery test target')
            action=min(choices)[1];row['selector']='ONE_DIAGNOSTIC_RECOVERY_GOAL'
            resumed=dict(step=step,position_m=position,cell=cell,whole_cell_safe=bool(env.safe[cell]),
                selected=asdict(observation.batch.slots[action]),goal_index=len(report['goals']))
        elif observation.tensors['action_mask'][-2]:
            action=observation.batch.continue_index;row['selector']='CONTINUE_DIAGNOSTIC_GOAL'
        else:
            action=observation.batch.wait_index;row['selector']='WAIT'
        observations.append(observation);actions.append(action);report['replay_records'].append(row)
        nxt,_,terminal,truncated,info=env.step(action,observation.batch.batch_id)
        print(f'START_RECOVERY step={step+1}/{steps} action={info["requested"]} '
              f'cell_safe={row["whole_cell_safe"]} poses={row["valid_pose_count"]} '
              f'root={root} stop={info["failure"]}',flush=True)
        if terminal or truncated:break
        observation=nxt
    arrays={k:np.stack([o.tensors[k] for o in observations]) for k in observations[0].tensors}
    arrays.update(action=np.array(actions),batch_id=np.array([o.batch.batch_id for o in observations]))
    np.savez_compressed(output/'diagnostic_observations.npz',**arrays)
    _audit_physics(report,cfg,task,limits,probe)
    if fixed:
        report['checks'].update(full_replay_budget=len(actions)==steps,exact_valid_actions=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
            no_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']))
        report['pass_scope']='fixed recorded actions through real Isaac; execution regression only, not learning or a teacher'
        report['replay_summary']=dict(mode='fixed_sequence',decisions=len(actions),declared_decisions=steps,
            terminal_count=sum(t['terminated'] for t in report['transitions']),planner_rejections=len(report['planner_failures']),
            certified_holds_retained=sum(e['event']=='CERTIFIED_HOLD_RETAINED' for e in report['events']),
            actual_dynamics_enforced=env.pc.get('enforce_actual_dynamics',True),training_or_exploration_success=False)
        report['passed']=bool(all(report['checks'].values()))
        (output/'replay_summary.json').write_text(json.dumps(report['replay_summary'],indent=2)+'\n')
        return
    post=report['replay_records'][len(prefix):]
    reproduced=any(not row['whole_cell_safe'] and row['point_clearance_m']>=env.clearance for row in post)
    completed=(resumed is not None and resumed['goal_index']<len(report['goals'])
        and report['goals'][resumed['goal_index']]['status']=='OBSERVED')
    restored=bool(completed and not resumed['whole_cell_safe'])
    expected=options['expect_recovery']
    report['checks'].update(full_replay_budget=len(actions)==steps,reproduced_safe_point_in_uncertified_cell=reproduced,
        exact_valid_actions=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
        no_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']),
        fixed_one_second_decisions=all(math.isclose(t['elapsed_s'],1.,abs_tol=1e-7) for t in report['transitions']),
        expected_recovery_outcome=restored if expected else resumed is None and all(row['valid_pose_count']==0 for row in post))
    summary=dict(prefix_decisions=len(prefix),decisions=len(actions),reproduced=reproduced,
        start_recovery_enabled=env.continuous_start_recovery,recovery_goal=resumed,recovery_goal_completed=bool(completed),
        regained_goal_execution_from_uncertified_cell=restored,
        forced_wait_decisions=sum(sum(d['action_mask'])==1 for d in report['decisions']),
        planner_rejections=len(report['planner_failures']),terminal_count=sum(t['terminated'] for t in report['transitions']),
        safety_overrides=sum(t['safety_overrides'] for t in report['transitions']),
        training_or_exploration_success=False)
    report['replay_summary']=summary;report['passed']=bool(all(report['checks'].values()))
    (output/'replay_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
