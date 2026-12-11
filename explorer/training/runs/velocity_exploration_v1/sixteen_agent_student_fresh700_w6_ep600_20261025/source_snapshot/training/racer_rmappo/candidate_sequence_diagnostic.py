"""Execute a declared diagnostic sequence through the real frozen actor interface.

This selector is deliberately NOT PPO, a deployable expert, or training data.
It can only select existing unmasked slots; it never inserts a requested pose
into a candidate batch. Missing actions fail the diagnostic instead of falling
back to a different policy or a direct waypoint execution path.
"""
from dataclasses import asdict
import json
import math
import numpy as np
from .region_env import RegionCandidateEnv
from .candidate_ppo import _audit_physics,candidate_components
from .exploration_planning import clearance_mask,_reachable


def select_sequence_action(observation,request):
    mask=observation.tensors['action_mask']
    if mask[-2]:return len(mask)-2
    if request.get('match','pose') not in ('pose','position'):
        raise ValueError('diagnostic match must be pose or position')
    options=[]
    for i,p in enumerate(observation.batch.slots):
        if p is None or not mask[i]:continue
        distance=math.dist(p.position_m,request['position_m'])
        yaw=abs(math.atan2(math.sin(p.yaw_rad-request['yaw_rad']),math.cos(p.yaw_rad-request['yaw_rad'])))
        if distance<1e-6 and (request.get('match','pose')=='position' or yaw<1e-6):
            options.append((yaw,i))
    if not options:raise ValueError('diagnostic target absent from frozen unmasked candidate slots')
    return min(options)[1]


def run_candidate_sequence(probe,cfg,task,mapper,capture,report,limits,output):
    options=task['candidate_sequence_diagnostic'];requests=options['targets']
    if not requests:raise ValueError('nonempty diagnostic target sequence required')
    env_class,_=candidate_components(task)
    env=env_class(probe,task,mapper,capture,limits,camera=cfg['camera'],
        bounds=(cfg['scene']['flight_bounds_min_m'],cfg['scene']['flight_bounds_max_m']),report=report,phase='eval')
    report.update(policy='fixed_candidate_sequence_diagnostic',ppo_connected=False,
        pass_scope='frozen candidate availability and true-flight execution; not learned exploration',
        exploration_success_demonstrated=False,diagnostic_sequence_requests=[],diagnostic_selection_error=None)
    observation=env.observe();initial_safe=env.safe.copy();start=env.state['position_m']
    initial_reachable=len(_reachable(mapper.snapshot(),initial_safe,start,**env.routing_kwargs)[0])
    requested_index=0;observations=[];actions=[]
    for step in range(options['max_decisions']):
        request=requests[requested_index]
        try:action=select_sequence_action(observation,request)
        except ValueError as error:
            report['diagnostic_selection_error']=str(error);break
        selected=observation.resolve(action,observation.batch.batch_id)
        if action<len(observation.batch.slots):
            report['diagnostic_sequence_requests'].append(dict(request_index=requested_index,time_s=env.now,
                map_revision=mapper.revision,request=request,selected=asdict(selected),
                batch_id=observation.batch.batch_id,selected_index=action,
                target_cell_initially_safe=bool(initial_safe[mapper.spec.index(selected.position_m)])))
        observations.append(observation);actions.append(action)
        nxt,reward,terminal,truncated,info=env.step(action,observation.batch.batch_id)
        print(f'CANDIDATE_SEQUENCE step={step+1} request={requested_index} action={info["requested"]} '
              f'completed={info["completed_goals"]} new={info["new_sensor_voxels"]}',flush=True)
        if info['completed_goals']:
            requested_index+=1
            if requested_index==len(requests):break
        elif env.active is None and report['goals'] and report['goals'][-1].get('status') not in (None,'OBSERVED'):
            report['diagnostic_selection_error']='observation attempt did not complete';break
        if terminal or truncated:break
        observation=nxt
    if not report['trace']:raise RuntimeError('diagnostic selected no executable candidate')
    arrays={k:np.stack([o.tensors[k] for o in observations]) for k in observations[0].tensors}
    arrays.update(action=np.array(actions),batch_id=np.array([o.batch.batch_id for o in observations]))
    np.savez_compressed(output/'diagnostic_observations.npz',**arrays)
    _audit_physics(report,cfg,task,limits,probe)
    final=mapper.snapshot();final_safe=clearance_mask(final,env.clearance,env.bounds,mode=env.clearance_mode)
    target_cell=final.spec.index(requests[-1]['position_m'])
    physical=[s for row in report['trace'] for s in row['substeps']]
    final_reachable=len(_reachable(final,final_safe,env.state['position_m'],**env.routing_kwargs)[0])
    report['checks'].update(all_declared_requests_completed=requested_index==len(requests),
        no_selection_error=report['diagnostic_selection_error'] is None,
        all_actions_from_frozen_unmasked_slots=all(d['action_mask'][d['selected_index']] for d in report['decisions']),
        no_action_substitution=all(not d['heuristic_fallback'] for d in report['decisions']),
        fixed_one_second_decisions=all(math.isclose(t['elapsed_s'],1.,abs_tol=1e-7) for t in report['transitions']),
        requested_new_cell_initially_blocked=not initial_safe[target_cell],
        requested_new_cell_finally_certified=bool(final_safe[target_cell]),
        actually_entered_requested_new_cell=any(final.spec.index(s['position_m'])==target_cell for s in physical),
        support_space_grew=final_reachable>initial_reachable)
    report['sequence_summary']=dict(requests_completed=requested_index,requested_count=len(requests),
        initial_reachable_cells=initial_reachable,final_reachable_cells=final_reachable,
        candidate_selection=task['mission']['active_observation'].get('selection','weighted_coverage_v1'),
        new_sensor_voxels=sum(t['new_sensor_voxels'] for t in report['transitions']),
        sim_duration_s=sum(t['elapsed_s'] for t in report['transitions']),
        final_position_m=env.state['position_m'],requested_new_cell=list(target_cell),
        exited_launch=report['episodes'][0]['longest_outside_launch_s']>0,
        learned_selection=False)
    report['passed']=bool(all(report['checks'].values()))
    (output/'sequence_summary.json').write_text(json.dumps(report['sequence_summary'],indent=2)+'\n')
