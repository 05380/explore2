#!/usr/bin/env python3
"""Attribute measured information to completed/partial goals in saved reports.

Raw first-unknown ray counts and total fused voxel novelty have different
supports. Only new runs with recorded view outcomes permit a resolved fraction.
No later map is used to manufacture a historical policy observation.
"""
import argparse
import json
from pathlib import Path


def audit(report):
    decisions={d['batch']['batch_id']:d for d in report['decisions']}
    lo=report['task_config']['map']['surveyed_launch_min_m']
    hi=report['task_config']['map']['surveyed_launch_max_m']
    def outside(position):
        return any(p<a or p>b for p,a,b in zip(position,lo,hi))
    goals=[]
    for i,goal in enumerate(report['goals']):
        d=decisions[goal['batch_id']]
        ranked=d['ranked']
        chosen=next(e for e in ranked if e['index']==d['selected_index'])
        rows=[r for r in report['trace'] if r['goal_index']==i and r['mode']=='EXECUTING']
        measured=sum(row.get('fusion',{}).get('new_sensor_voxels',0) for row in rows)
        if goal['completed'] and 'measured_new_sensor_voxels_during_execution' in goal:
            assert goal['measured_new_sensor_voxels_during_execution']==measured
        outcome=goal.get('view_outcome')
        if outcome:
            assert outcome['predicted_cells']==outcome['resolved_predicted_cells']+outcome['unresolved_predicted_cells']
            assert outcome['outcome_map_revision']>outcome['prediction_map_revision']
            assert outcome['measured_new_sensor_voxels_during_execution']==measured
        outside_entries=[e for e in ranked if outside(d['batch']['slots'][e['index']]['position_m'])]
        goals.append(dict(goal_index=i,start_time_s=goal['start_time_s'],completed=goal['completed'],
            target_position_m=goal['pose']['position_m'],target_yaw_rad=goal['pose']['yaw_rad'],
            target_outside_launch=outside(goal['pose']['position_m']),source=goal['pose']['source'],
            measured_new_sensor_voxels_during_execution=measured,
            selected_features=chosen,ranked_outside_candidates=len(outside_entries),
            top_outside_rank=next((j for j,e in enumerate(ranked) if e in outside_entries),None),
            predicted_cells=outcome['predicted_cells'] if outcome else None,
            resolved_predicted_cells=outcome['resolved_predicted_cells'] if outcome else None))
    outcomes=[g for g in goals if g['predicted_cells'] is not None]
    predicted=sum(g['predicted_cells'] for g in outcomes)
    resolved=sum(g['resolved_predicted_cells'] for g in outcomes)
    return dict(schema='exploration_v3_observation_outcome_audit',goals=goals,
        completed_outside_goals=sum(g['completed'] and g['target_outside_launch'] for g in goals),
        completed_goals_with_view_outcomes=len(outcomes),predicted_cell_attempts=predicted,
        resolved_cell_attempts=resolved,resolved_prediction_fraction=resolved/predicted if predicted else None,
        report_passed=report['passed'],failed_checks=[k for k,v in report['checks'].items() if not v],
        note='Cell attempts may repeat across goals; not coverage. Measured novelty includes transit. Unknown remains blocked. Heuristic utility is not PPO reward.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=audit(json.loads(args.report.read_text()))
    output=args.output or args.report.parent/'observation_outcome_audit.json'
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='goals'},indent=2))


if __name__=='__main__':main()
