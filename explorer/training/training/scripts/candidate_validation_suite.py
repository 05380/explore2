"""Predeclared C1 room variants and stage-local competence checks."""
import copy
import math


def make_task(base, case, *, mode, seed):
    if mode not in ('greedy','categorical') or type(seed) is not int or seed<0:
        raise ValueError('explicit evaluation mode and action seed required')
    cx,cy=case['room_center_xy_m'];hx,hy=case['room_half_size_xy_m'];spawn=case['spawn_position_m']
    if len(spawn)!=3 or not all(math.isfinite(x) for x in [cx,cy,hx,hy,*spawn]) or min(hx,hy)<=0:
        raise ValueError('invalid room geometry')
    task=copy.deepcopy(base)
    geometry={
        'room_east_west_negative':([cx-hx,cy,2.5],[.2,2*hy+.2,5.]),
        'room_east_west_positive':([cx+hx,cy,2.5],[.2,2*hy+.2,5.]),
        'room_north_south_negative':([cx,cy-hy,2.5],[2*hx+.2,.2,5.]),
        'room_north_south_positive':([cx,cy+hy,2.5],[2*hx+.2,.2,5.]),
        'room_ceiling':([cx,cy,4.8],[2*hx+.2,2*hy+.2,.2]),
    }
    if {o['name'] for o in task['scene_override']['obstacles']}!=set(geometry):
        raise ValueError('expected the C1a five-box room')
    for obstacle in task['scene_override']['obstacles']:
        obstacle['position_m'],obstacle['size_m']=geometry[obstacle['name']]
    lower=task['map']['surveyed_launch_min_m'];upper=task['map']['surveyed_launch_max_m']
    if not all(lower[i]<spawn[i]<upper[i] for i in range(3)):
        raise ValueError('spawn must remain inside declared surveyed box')
    for obstacle in task['scene_override']['obstacles']:
        p,size=obstacle['position_m'],obstacle['size_m']
        if all(upper[i]>p[i]-size[i]/2 and lower[i]<p[i]+size[i]/2 for i in range(3)):
            raise ValueError('room intersects surveyed prior')
    task['scene_override']['spawn_position_m']=list(spawn)
    task['comparison'].update(network_action_mode=mode,action_sampling_seed=seed)
    return task


def competence(summary, limits):
    fields={
        'new_information':summary['new_sensor_voxels']>=limits['minimum_new_voxels'],
        'new_safe_cells':summary['first_certified_connected_cells']>=limits['minimum_new_safe_cells'],
        'new_cells_reached_and_observed':summary['distinct_new_cells_with_completed_observation']>=limits['minimum_distinct_new_cells_observed'],
        'completed_goals':summary['completed_goals']>=limits['minimum_completed_goals'],
        'path_length':summary['path_length_m']>=limits['minimum_path_length_m'],
        'excursion':summary['max_excursion_m']>=limits['minimum_excursion_m'],
        'outer_gap':summary['run_minimum_outer_gap_m']>=limits['minimum_outer_gap_m'],
        'planner_failures':summary['planner_failures']<=limits['maximum_planner_failures'],
        'safety_overrides':summary['safety_overrides']<=limits['maximum_safety_overrides'],
        'safety_terminations':summary['terminated']<=limits['maximum_safety_terminations'],
    }
    return dict(passed=all(fields.values()),checks=fields)


def promotion(cases, limits, integrity):
    # Same configuration must pass rule feasibility AND both final action modes.
    successes=[name for name,c in cases.items() if all(c[k]['competence']['passed'] for k in ('rule','after_greedy','after_sampled'))]
    improved={mode:sum(c['after_'+mode]['summary']['distinct_new_cells_with_completed_observation']>
        c['before_'+mode]['summary']['distinct_new_cells_with_completed_observation'] for c in cases.values()) for mode in ('greedy','sampled')}
    checks=dict(integrity=bool(integrity),five_predeclared_cases=len(cases)==5,
        rule_and_both_final_modes=len(successes)>=limits['minimum_cases_passing_rule_and_both_final_modes'],
        greedy_improvement=improved['greedy']>=limits['minimum_improved_cases_per_mode'],
        sampled_improvement=improved['sampled']>=limits['minimum_improved_cases_per_mode'])
    return dict(passed=all(checks.values()),checks=checks,passing_cases=successes,improved_cases=improved)
