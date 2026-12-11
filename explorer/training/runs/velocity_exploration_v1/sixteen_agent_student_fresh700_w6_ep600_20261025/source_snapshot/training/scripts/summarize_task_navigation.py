#!/usr/bin/env python3
"""Summarize completed rule diagnostics without claiming PPO or swarm learning."""
import argparse,hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def summarize(root):
    results={};checks={}
    for name in ('rule96','north96'):
        d=root/name;r=json.loads((d/'report.json').read_text());gate=json.loads((d/'evaluation_gate.json').read_text())
        nav=json.loads((d/'task_navigation_audit.json').read_text());depth=json.loads((d/'depth_evidence_audit.json').read_text())
        ep=r['episodes'][0];events=nav['settled_task_arrivals'];entry=events[0]['time_s'] if events else float('inf')
        # Evaluate responsibility membership from configured box geometry.
        task=r['task_config'];region=task['region_tasks']['regions'][task['region_tasks']['evaluation_region']];mc=task['map']
        indices=np.indices(mc['shape']).reshape(3,-1).T
        points=np.asarray(mc['origin'])+(indices+.5)*mc['resolution']
        mask=np.all((points>=region['lower'])&(points<region['upper']),axis=1).reshape(mc['shape'])
        with np.load(d/'final_map.npz') as x:
            # Map state encoding is archived in the immutable mapping source.
            import sys
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
            from racer_rmappo.exploration_mapping import UNKNOWN,FREE,OCCUPIED
            counts=dict(task_cells=int(mask.sum()),sensor_seen=int(np.count_nonzero(mask&x['sensor_seen'])),
                unknown=int(np.count_nonzero(mask&(x['state']==UNKNOWN))),
                free=int(np.count_nonzero(mask&(x['state']==FREE))),occupied=int(np.count_nonzero(mask&(x['state']==OCCUPIED))))
        after=sum(t['region_credit']['assigned_new_sensor_voxels'] for t in r['trace'] if t['time_s']>entry and 'region_credit' in t)
        results[name]=dict(region=task['region_tasks']['evaluation_region'],entered_task=r['comparison_summary']['entered_task'],
            first_entry_s=r['comparison_summary']['first_task_entry_s'],settled_arrival_s=entry-ep['start_time_s'] if events else None,
            assigned_new_sensor_voxels=r['comparison_summary']['assigned_new_sensor_voxels'],assigned_new_after_arrival=after,
            map_counts=counts,depth_frames=depth['frames'],
            completed_goals=r['comparison_summary']['completed_goals'],native_wall_s=r['comparison_summary']['wall_s'],
            **r['metrics'],report_sha256=hashlib.sha256((d/'report.json').read_bytes()).hexdigest())
        checks.update({name+':integrity':gate['passed'],name+':settled_entry':nav['passed'] and nav['entered_and_settled'],
            name+':post_arrival_information':after>0,name+':rule_not_ppo':not r['ppo_connected'] and r['policy']=='region_comparison_rule'})
    suites=ET.parse(root/'pytest.xml').getroot().findall('testsuite')
    tests=sum(int(s.attrib['tests']) for s in suites)
    checks['regression_tests']=tests>0 and all(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0))==0 for s in suites)
    checkpoint=root.parent/'depth10_long61440_20261010/user_stopped_checkpoint.pt'
    checks['old_checkpoint_preserved']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()=='185f6509b3d5b3ac69f807693193c29c502da996995d20947d3b4e7412e9bc31'
    result=dict(passed=all(checks.values()),scope=__doc__,checks=checks,tests_passed=tests,cases=results,
        isaac_ppo_updates=0,full_vector_ppo_attached=False,autonomous_task_completion_scheduler=False,
        multi_drone_exploration_proven=False,remaining=['Task completion/termination semantics',
            'Full cloned-environment candidate/trajectory/PPO integration',
            'Long PPO training and held-out layouts at meaningful task scale'])
    (root/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    raise SystemExit(0 if summarize(a.root.resolve())['passed'] else 2)
