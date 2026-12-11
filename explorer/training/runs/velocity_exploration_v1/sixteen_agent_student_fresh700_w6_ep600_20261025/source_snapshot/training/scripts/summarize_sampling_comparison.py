#!/usr/bin/env python3
"""Matched action-mode comparison: changing evaluation is not policy learning."""
import argparse,hashlib,json
from pathlib import Path


def summarize(root):
    protocol=json.loads((root/'protocol.json').read_text());baseline=Path(protocol['baseline'])
    base=json.loads((baseline/'report.json').read_text());bg=json.loads((baseline/'evaluation_gate.json').read_text())
    checks=dict(baseline_audited=bg['passed'],baseline_checkpoint=base['comparison_checkpoint']['sha256']==protocol['checkpoint_sha256'],
        immutable_checkpoint=hashlib.sha256((root/'policy.pt').read_bytes()).hexdigest()==protocol['checkpoint_sha256'])
    def compact(r,g):
        s=g['summary'];ts=r['transitions'];return dict(decisions=len(ts),new_sensor_voxels=s['new_sensor_voxels'],new_connected_cells=s['first_certified_connected_cells'],
            distinct_new_cells_with_observation=s['distinct_new_cells_with_completed_observation'],
            wait_decisions=sum(t['requested']=='WAIT' for t in ts),pose_decisions=sum(t['requested']=='POSE' for t in ts),
            completed_goals=s['completed_goals'],outside_candidate_decisions=r['comparison_summary']['outside_candidate_decisions'],
            final_reachable_outside_launch_cells=r['comparison_records'][-1]['diagnostic']['reachable_outside_launch_cells'],
            max_excursion_m=s['max_excursion_m'],longest_outside_launch_s=s['longest_outside_launch_s'],
            min_obstacle_outer_gap_m=s['run_minimum_outer_gap_m'],planner_failures=s['planner_failures'],safety_overrides=s['safety_overrides'],terminated=s['terminated'],
            return_sum=s['return_sum'],last_120s_new_sensor_voxels=sum(t['new_sensor_voxels'] for t in ts[-120:]),outward_gate_passed=g['outward_gate_passed'])
    cases={'greedy_existing':compact(base,bg)}
    for seed in protocol['sampling_seeds']:
        name=f'sampled_{seed}';r=json.loads((root/name/'report.json').read_text());g=json.loads((root/name/'evaluation_gate.json').read_text())
        task=json.loads(json.dumps(r['task_config']));task['comparison'].pop('network_action_mode');task['comparison'].pop('action_sampling_seed')
        checks[name+'_full_audit']=g['passed']
        checks[name+'_same_task']=task==base['task_config']
        checks[name+'_same_sensor_physics_vehicle']=r['config']==base['config'] and r['vehicle']==base['vehicle']
        checks[name+'_same_initial_observation']=g['initial_observation_sha256']==bg['initial_observation_sha256']
        checks[name+'_same_weights']=r['comparison_checkpoint']['sha256']==protocol['checkpoint_sha256']
        checks[name+'_full_budget']=len(r['transitions'])==len(base['transitions'])==protocol['steps']
        cases[name]=compact(r,g)
    result=dict(passed=all(checks.values()),checks=checks,cases=cases,scope=protocol['scope'],
        interpretation='Sampling reduces greedy WAIT and continues gathering information, but no outside-launch candidate became available in either rollout; support closure remains incomplete.',
        weights_updated=False,learning_improvement_proven=False,region_completion_proven=False,swarm_proven=False)
    (root/'sampling_comparison.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();r=summarize(a.root)
    print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 2)
