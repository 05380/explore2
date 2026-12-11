#!/usr/bin/env python3
"""Attribute actual information to completed pose executions, without truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);args=p.parse_args()
    root=args.directory;rows=[];summary={}
    for name in ('rule','untrained','ppo'):
        directory=root/name
        if not (directory/'report.json').exists():continue
        r=json.loads((directory/'report.json').read_text());a=np.load(directory/'comparison_observations.npz')
        decisions={d['batch']['batch_id']:(i,d) for i,d in enumerate(r['decisions'])}
        start_rows=len(rows)
        for goal in r['goals']:
            if not goal['completed']:continue
            i,d=decisions[goal['batch_id']];index=d['selected_index'];features=a['candidates'][i,index]
            frames=[f for f in r['frames'] if goal['start_time_s']<f['stamp']['time_s']<=goal['end_time_s']+1e-8]
            rows.append(dict(policy=name,candidate_id=goal['pose']['candidate_id'],source=goal['pose']['source'],
                start_time_s=goal['start_time_s'],duration_s=goal['end_time_s']-goal['start_time_s'],
                predicted_first_unknown_ray_hits=float(features[6]*64),
                predicted_regional_first_unknown_ray_hits=float(features[17]*64),
                actual_new_sensor_voxels=sum(f['fusion']['new_sensor_voxels'] for f in frames),
                actual_regional_new_voxels=sum(f.get('region_credit',{}).get('assigned_new_sensor_voxels',0) for f in frames),
                valid_depth_rays=sum(f['fusion']['valid_rays'] for f in frames),
                previously_visited_count_approx=float(features[8]*5),
                position_m=goal['pose']['position_m'],yaw_rad=goal['pose']['yaw_rad']))
        own=rows[start_rows:]
        summary[name]=dict(completed_views=len(own),
            positive_prediction_zero_actual_views=sum(x['predicted_first_unknown_ray_hits']>0 and x['actual_new_sensor_voxels']==0 for x in own),
            repeated_completed_views=sum(x['previously_visited_count_approx']>0 for x in own))
    result=dict(scope='predicted first-hit cells and measured voxel counts have different units; do not treat their ratio as accuracy',
                summary=summary,completed_views=rows)
    (root/'goal_information_audit.json').write_text(json.dumps(result,indent=2))
    if rows:
        with (root/'goal_information.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
