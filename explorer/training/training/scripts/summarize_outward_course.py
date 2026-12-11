#!/usr/bin/env python3
"""Read audited fixed-policy course evaluations without changing the experiment.

Physical exploration metrics are kept separate from potential reward. Missing
checkpoints remain pending; a partial table never implies course completion.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
from summarize_evaluation_productivity import summarize as productivity
from summarize_outward_evaluation import summarize as outward


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def expected_evaluations(protocol):
    result=[dict(name='pilot_ppo',arm='common_initial',steps=0,mode='categorical'),
            dict(name='pilot_rule',arm='rule_reference',steps=None,mode='greedy')]
    final=max(protocol['evaluation_at_new_steps'])
    for steps in protocol['evaluation_at_new_steps']:
        for arm in protocol['arms']:
            for mode in ('greedy','categorical','shifted') if steps==final else ('greedy','categorical'):
                result.append(dict(name=f'{arm}_{steps:05d}_{mode}',arm=arm,steps=steps,mode=mode))
    return result


def summarize(root,output):
    output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text());state=json.loads((root/'driver_status.json').read_text())
    rows=[];pending=[];failed=[];evidence={}
    for item in expected_evaluations(protocol):
        name=item['name'];directory=root/name;gate_path=directory/'evaluation_gate.json'
        if not gate_path.is_file():pending.append(name);continue
        try:gate=json.loads(gate_path.read_text())
        except json.JSONDecodeError:pending.append(name);continue  # auditor is still publishing
        if not gate['passed']:failed.append(name);continue
        # Reuse only unchanged, independently audited inputs and matching analysis tools.
        signature=dict(report=sha(directory/'report.json'),gate=sha(gate_path),
            outward_script=sha(Path(__file__).with_name('summarize_outward_evaluation.py')),
            productivity_script=sha(Path(__file__).with_name('summarize_evaluation_productivity.py')))
        cached=output/(name+'.json');data=json.loads(cached.read_text()) if cached.exists() else None
        if data is None or data['signature']!=signature:
            data=dict(signature=signature,outward=outward(directory),productivity=productivity(directory))
            write(cached,data)
        o,p=data['outward'],data['productivity'];last=[w for w in p['windows'] if w['first_step']>=p['steps']-120]
        if sum(w['elapsed_s'] for w in last)<119.99:raise ValueError('full final 120 seconds required')
        zero=sum(w['completed_goals_zero_progress'] for w in last);completed=sum(w['completed_goals'] for w in last)
        row=dict(item,integrity_passed=True,maximum_actual_x_m=o['maximum_actual_x_m'],
            continuous_east_outside_s=o['longest_continuous_east_outside_s'],
            distinct_verified_far_observed_cells=o['distinct_verified_far_observed_cells'],
            new_observed_voxels=o['measured_new_voxels'],new_safe_connected_cells=o['first_safe_connected_cells'],
            tail_new_voxels=o['last_120_steps_new_voxels'],tail_assigned_new_voxels=o['last_120_steps_assigned_new_voxels'],
            tail_new_connected_cells=sum(w['new_connected_cells'] for w in last),
            tail_completed_goals=completed,tail_zero_progress_completed_goals=zero,
            tail_zero_progress_fraction=zero/completed if completed else None,
            tail_outside_candidate_opportunities=sum(w['outside_candidate_opportunities'] for w in last),
            tail_planner_failures=sum(w['planner_failures'] for w in last),
            potential_return=o['task_potential_return'],unshaped_return=o['unshaped_return'],
            minimum_actual_outer_gap_m=o['minimum_actual_outer_gap_m'])
        if row['tail_new_voxels']!=sum(w['new_voxels'] for w in last):raise ValueError('tail novelty mismatch')
        if row['tail_assigned_new_voxels']!=sum(w['assigned_new_voxels'] for w in last):raise ValueError('tail task novelty mismatch')
        rows.append(row);evidence[name]=signature
    result=dict(schema='audited_outward_course_progress_v1',snapshot_unix_s=time.time(),course=str(root.resolve()),
        protocol_sha256=sha(root/'protocol.json'),source_checkpoint_steps=protocol['source_checkpoint_steps'],
        source_checkpoint_sha256=protocol['initial_checkpoint_sha256'],
        driver_status=state['status'],expected_evaluations=len(expected_evaluations(protocol)),
        completed_evaluations=len(rows),pending_evaluations=pending,failed_evaluations=failed,
        course_complete=state['status']=='complete' and not pending and not failed,evaluations=rows,evidence=evidence,
        script_sha256=sha(Path(__file__)),scope='Fixed-policy evaluation episodes only; no training-rollout mixing, no automatic promotion.',
        limitations=['One episode per policy/mode/checkpoint; no significance claim.',
            'Common initial PPO pilot is categorical; there is no greedy baseline pilot.',
            'Shifted uses another spawn, not another obstacle layout.',
            'A completed new-cell observation can include transit gain, not necessarily useful endpoint sensor novelty.',
            'Outside candidate opportunities include all launch-box faces; actual east movement is measured separately.',
            'Unshaped return removes potential only; arrival bonuses remain and are not coverage.',
            'No full-region or multi-drone completion is implied.'])
    write(output/'progress.json',result)
    if rows:
        tmp=output/'metrics.tmp'
        with tmp.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        tmp.replace(output/'metrics.csv')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('course',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--watch',action='store_true');p.add_argument('--poll-seconds',type=float,default=30.)
    args=p.parse_args()
    if not 10<=args.poll_seconds<=60:p.error('poll interval must be 10..60 seconds')
    while True:
        result=summarize(args.course,args.output)
        print(json.dumps({k:result[k] for k in ('driver_status','completed_evaluations','expected_evaluations','course_complete')}),flush=True)
        if not args.watch or result['driver_status'] in ('complete','failed'):return
        status=json.loads((args.course/'driver_status.json').read_text())
        if not Path('/proc',str(status['pid'])).exists():raise RuntimeError('course driver disappeared; summary remains partial')
        time.sleep(args.poll_seconds)


if __name__=='__main__':main()
