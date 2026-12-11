#!/usr/bin/env python3
"""Paired sensor-range intervention from completed native evaluations, not learning curves."""
import argparse,copy,hashlib,json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def load_case(root,name):
    directory=root/name;report=json.loads((directory/'report.json').read_text());gate=json.loads((directory/'evaluation_gate.json').read_text())
    if not gate['passed'] or gate['report_sha256']!=sha(directory/'report.json'):
        raise ValueError('completed independent native evaluation required')
    ts=report['transitions'];camera=report['config']['camera'];stride=report['task_config']['sensor']['pixel_stride']
    total=len(report['frames'])*len(range(0,camera['width'],stride))*len(range(0,camera['height'],stride));valid=sum(f['fusion']['valid_rays'] for f in report['frames'])
    goals=report['goals'];summary=report['comparison_summary']
    row=dict(range_m=[camera['min_depth_m'],camera['max_depth_m']],depth_frames=len(report['frames']),valid_rays=valid,sampled_rays=total,valid_percent=100*valid/total,
        initial_frame_new_voxels=report['frames'][0]['fusion']['new_sensor_voxels'],new_voxels_after_initial=sum(t['new_sensor_voxels'] for t in ts),
        assigned_new_voxels=sum(t['assigned_new_sensor_voxels'] for t in ts),new_safe_cells=sum(t['first_certified_cells_this_step'] for t in ts),
        outside_candidate_decisions=summary['outside_candidate_decisions'],completed_goals=summary['completed_goals'],closed_no_valid_depth_goals=sum(g.get('status')=='NO_VALID_DEPTH' for g in goals),
        max_excursion_m=summary['max_excursion_m'],outside_launch_s=summary['longest_outside_launch_s'],return_sum=summary['return_sum'],
        minimum_actual_outer_gap_m=report['metrics']['min_actual_surface_gap_lower_bound_m'],report_sha256=sha(directory/'report.json'),gate_sha256=sha(directory/'evaluation_gate.json'))
    return report,row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    checks={};rows={}
    for name in ('ppo','rule'):
        before,br=load_case(a.before,name);after,ar=load_case(a.after,name)
        cfg=copy.deepcopy(after['config']);cfg['camera']['max_depth_m']=before['config']['camera']['max_depth_m']
        changes={k for k in set(before['source_sha256'])|set(after['source_sha256']) if before['source_sha256'].get(k)!=after['source_sha256'].get(k)}
        checks[name+'_config_only_far_clip']=cfg==before['config'] and br['range_m']==[.2,5.] and ar['range_m']==[.2,10.]
        checks[name+'_task_vehicle_budget_identical']=before['task_config']==after['task_config'] and before['vehicle']==after['vehicle'] and len(before['transitions'])==len(after['transitions'])==96
        checks[name+'_runtime_source_unchanged']=changes=={'configs/bridge_outdoor_trees_isaac.yaml'}
        checks[name+'_new_sample_ledger_reconciles']=sum(f['fusion']['new_sensor_voxels'] for f in after['frames'][1:])==ar['new_voxels_after_initial']
        rows[name]=dict(before=br,after=ar)
    checks['same_policy_weights']=sha(a.before/'policy.pt')==sha(a.after/'policy.pt')
    result=dict(passed=all(checks.values()),checks=checks,cases=rows,policy_updates=0,script_sha256=sha(Path(__file__)),scope='Two 96 s fixed-selector episodes, one layout and seed; changed range changes observations and actions. No evidence of learning improvement or multi-drone exploration.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2));assert result['passed']
if __name__=='__main__':main()
