#!/usr/bin/env python3
"""Verify and summarize bounded native forest experiments, retaining failures."""
import argparse,hashlib,json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-clearance-mode-change',action='store_true',
        help='Permit only planning.clearance_mode to differ; still enforce all physical limits and task gates.')
    args=parser.parse_args();records=[];reports=[]
    for run in args.runs:
        r=json.loads((run/'report.json').read_text());e=json.loads((run/'execution.json').read_text())
        verified=all(hashlib.sha256((run/'source_snapshot'/key).read_bytes()).hexdigest()==value
                     for key,value in r['source_sha256'].items())
        shutdown='ISAAC_NATIVE_SHUTDOWN_RETURNED' in run.with_suffix('.log').read_text()
        assert verified and shutdown
        assert e['exit_code']==(0 if r['passed'] else 2)
        records.append(dict(run=str(run),passed=r['passed'],exit_code=e['exit_code'],
            source_hashes_verified=verified,native_shutdown_returned=shutdown,
            failed_checks=[k for k,v in r['checks'].items() if not v],
            active_observation=r.get('active_observation'),route_clearance_mode=r['task_config']['planning'].get('clearance_mode','cube'),metrics=r['metrics'],
            all_fixture_shapes_verified=all(x['verified'] for x in r['fixture_geometry']),
            max_reachable_safe_cells=max(d['reachable_safe_voxels'] for d in r['decisions']),
            max_reachable_outside_prior=max(d['reachable_outside_prior'] for d in r['decisions'])))
        reports.append(r)
    identical={}
    for key in ('scene','camera','sim','control','drone'):
        identical[key]=all(r['config'][key]==reports[0]['config'][key] for r in reports)
    for key in ('map','sensor','planning','execution'):
        configs=[dict(r['task_config'][key]) for r in reports]
        if key=='planning' and args.allow_clearance_mode_change:
            for config in configs: config.pop('clearance_mode',None)
        identical[key]=all(config==configs[0] for config in configs)
    # Variant policies may differ, but acceptance gates and mission budgets may not.
    policy_keys={'candidate_utility','active_scan','active_observation','observation_memory'}
    missions=[{k:v for k,v in r['task_config']['mission'].items() if k not in policy_keys} for r in reports]
    identical['mission_controls_and_gates']=all(m==missions[0] for m in missions)
    identical['time_budget']=len({r['task_config']['mission']['max_sim_time_s'] for r in reports})==1
    assert all(identical.values())
    result=dict(schema='exploration_v3_forest_native_comparison',same_conditions=identical,
        cases=records,allowed_planning_difference='clearance_mode' if args.allow_clearance_mode_change else None,
        ppo_connected=False,multi_drone_verified=False,
        full_site_exploration_verified=False,
        comparison_scope='Single deterministic simplified open patch, fixed simulated time budget; different observation/selection baselines, not a general efficiency claim.')
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
