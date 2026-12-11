#!/usr/bin/env python3
"""Offline proposal only: identify repeated zero-progress task-entry viewpoints.

Does not change an action, mask, reward or simulation. Alternative trajectories
cannot be inferred from this replay. Transit before arrival and residual/frontier
views are exempt, as are viewpoints with predicted regional information.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def audit(directory):
    report=json.loads((directory/'report.json').read_text());rows=[]
    with np.load(directory/'comparison_observations.npz') as archive:
        data={key:archive[key] for key in ('ego','candidates','action_mask')}
        for i,d in enumerate(report['decisions']):
            now=d['time_s'];blocked=[]
            arrived=any(a['episode_id']==d['episode_id'] and a['time_s']<=now for a in report['task_arrivals'])
            # Preserve opportunities to maintain a fully classified map while
            # the completion verifier waits for its existing two-second dwell.
            if not arrived or data['ego'][i,-2]>=1.:continue
            for index,pose in enumerate(d['batch']['slots']):
                if (pose is None or pose['source']!='task_view' or not data['action_mask'][i,index]
                        or data['candidates'][i,index,17]>0):continue
                matches=[r for r in report['execution_feedback'] if r['episode_id']==d['episode_id']
                    and 0<=now-r['time_s']<30. and r['map_revision']<=d['batch']['map_revision']
                    and math.dist(r['position_m'],pose['position_m'])<1e-6
                    and abs(math.atan2(math.sin(r['yaw_rad']-pose['yaw_rad']),math.cos(r['yaw_rad']-pose['yaw_rad'])))<1e-6]
                matches=sorted(matches,key=lambda r:r['time_s'])[-2:]
                if len(matches)==2 and all(r['outcome']=='OBSERVED' and r['settled_frames']>0 for r in matches):
                    if all(r['new_sensor_voxels']==0 and r['newly_connected_cells']==0 for r in matches):blocked.append(index)
            if blocked:
                rows.append(dict(time_s=now,blocked_indices=blocked,selected_would_be_blocked=d['selected_index'] in blocked,
                    available_pose_alternatives=int(data['action_mask'][i,:64].sum())-len(blocked)))
    return dict(directory=str(directory),scope=__doc__,decisions_with_redundant_views=len(rows),
        selected_actions_affected=sum(r['selected_would_be_blocked'] for r in rows),
        minimum_remaining_pose_choices=min((r['available_pose_alternatives'] for r in rows),default=None),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directories',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=dict(scope=__doc__,cases=[audit(d) for d in a.directories])
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([dict(directory=r['directory'],selected_actions_affected=r['selected_actions_affected'],minimum_remaining_pose_choices=r['minimum_remaining_pose_choices']) for r in result['cases']],indent=2))
