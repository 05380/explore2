#!/usr/bin/env python3
"""Audit-linked candidate-proposal comparison and measured support recovery."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
if not (ROOT/'training/racer_rmappo').is_dir():ROOT=Path(__file__).resolve().parent.parent/'frozen/training'
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,MapSnapshot,FREE,UNKNOWN,OCCUPIED
from racer_rmappo.exploration_planning import clearance_offsets,clearance_mask,_reachable
from racer_rmappo.native_trajectory import VehicleLimits
from summarize_c1b_straight_pilot import summarize


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def analyze(root):
    pilot=summarize(root);protocol=json.loads((root/'protocol.json').read_text());parent=Path(protocol['parent'])
    assert protocol['schema']=='c1b_panorama_probe_v1'
    checks=dict(pilot_integrity=pilot['passed']);cases={};evidence=[]
    probe=protocol['suite']['support_diagnostic'];missing=np.asarray(probe['reference_missing_cells'],int);cell=tuple(probe['probe_cell'])
    for item in protocol['planned']:
        name=item['name'];variant=item['variant'];directory=root/name;baseline=parent/('straight__'+variant)
        r=json.loads((directory/'report.json').read_text());old=json.loads((baseline/'report.json').read_text())
        gate=json.loads((directory/'evaluation_gate.json').read_text());old_gate=json.loads((baseline/'evaluation_gate.json').read_text())
        checks[name+':baseline_audited']=old_gate['passed'] and old_gate['report_sha256']==sha(baseline/'report.json')
        checks[name+':same_execution_code']={p:h for p,h in r['source_sha256'].items() if p.endswith('.py')}=={p:h for p,h in old['source_sha256'].items() if p.endswith('.py')}
        checks[name+':same_physics']=r['config']==old['config'] and r['vehicle']==old['vehicle']
        a,b=r['task_config'],old['task_config'];keys=set(a)-{'mission','comparison','diagnostic_scope'}
        checks[name+':only_candidate_configuration_changed']=all(a[k]==b[k] for k in keys) and {k:v for k,v in a['mission'].items() if k!='active_observation'}=={k:v for k,v in b['mission'].items() if k!='active_observation'}
        checks[name+':same_evaluation_mode_seed_budget']=all(a['comparison'].get(k)==b['comparison'].get(k) for k in ['steps','seed','network_action_mode','action_sampling_seed','rule_selector'])
        with np.load(directory/'initial_map.npz') as x,np.load(baseline/'initial_map.npz') as y:
            checks[name+':same_initial_sensor_map_and_pose']=all(np.array_equal(x[k],y[k],equal_nan=True) for k in ['depth','state','sensor_seen','trusted_launch','position','orientation_wxyz','origin','resolution'])
        if item['checkpoint'] is not None:checks[name+':same_model']=r['comparison_checkpoint']['sha256']==old['comparison_checkpoint']['sha256']
        mc=a['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        limits=VehicleLimits.from_config(r['vehicle']);gap=limits.obstacle_center_distance+a['planning']['tracking_margin_m']
        bounds=(r['config']['scene']['flight_bounds_min_m'],r['config']['scene']['flight_bounds_max_m'])
        support=np.array(cell)+np.array(clearance_offsets(spec.resolution,gap,a['planning']['clearance_mode']))
        assert np.all(support>=0) and np.all(support<spec.shape) and np.all(spec.center(cell)>=bounds[0]) and np.all(spec.center(cell)<=bounds[1])
        all_eight_time=probe_safe_time=None;timelines=[];initial_t=r['frames'][0]['stamp']['time_s']
        for f in r['frames']:
            with np.load(directory/f['depth_evidence_path']) as d:
                free=(d['state_after'][tuple(missing.T)]==FREE)&d['sensor_seen_after'][tuple(missing.T)]
                certificate=bool(np.all(d['state_after'][tuple(support.T)]==FREE))
                count=int(np.sum(free));elapsed=f['stamp']['time_s']-initial_t
                if count==8 and all_eight_time is None:all_eight_time=elapsed
                if certificate and probe_safe_time is None:probe_safe_time=elapsed
                timelines.append(dict(sequence=f['stamp']['sequence'],elapsed_s=elapsed,reference_support_measured_free=count,whole_probe_cell_certified=certificate))
                if f is r['frames'][-1]:
                    snap=MapSnapshot(spec,f['stamp']['episode_id'],int(d['map_revision_after']),float(d['time_s']),d['state_after'],d['sensor_seen_after'],d['trusted_launch'])
        safe=clearance_mask(snap,gap,bounds,mode=a['planning']['clearance_mode'])
        checks[name+':probe_stencil_matches_planner']=bool(safe[cell])==timelines[-1]['whole_probe_cell_certified']
        reachable=_reachable(snap,safe,r['trace'][-1]['position_m'],start_clearance_m=gap,bounds=bounds)[0]
        poses=[d['batch']['slots'][d['selected_index']] for d in r['decisions'] if d['selected_index']<64]
        available=[p for d in r['decisions'] for p in d['batch']['slots'] if p is not None]
        s=gate['summary'];bs=old_gate['summary']
        cases[variant]=dict(baseline_summary=bs,summary=s,
            reference_support_measured_free_final=timelines[-1]['reference_support_measured_free'],first_all_reference_support_free_elapsed_s=all_eight_time,
            probe_finally_certified=bool(safe[cell]),probe_finally_reachable=cell in reachable,first_probe_certified_elapsed_s=probe_safe_time,
            probe_unknown_support_final_count=int(np.sum(snap.state[tuple(support.T)]==UNKNOWN)),
            probe_occupied_support_final_count=int(np.sum(snap.state[tuple(support.T)]==OCCUPIED)),
            selected_pose_height_range_m=[min(p['position_m'][2] for p in poses),max(p['position_m'][2] for p in poses)] if poses else None,
            candidate_height_range_m=[min(p['position_m'][2] for p in available),max(p['position_m'][2] for p in available)],
            selected_low_poses=sum(p['position_m'][2]<=2.1 for p in poses),
            selected_noncardinal_headings=sum(bool(abs(np.sin(2*p['yaw_rad']))>.5) for p in poses),
            final_reference_support_unknown_cells=[list(map(int,c)) for c in missing if snap.state[tuple(c)]!=FREE or not snap.sensor_seen[tuple(c)]],
            last_24_steps_new_voxels=sum(t['new_sensor_voxels'] for t in r['transitions'][-24:]),
            outward=pilot['cases'][variant]['checks'],outward_gate_passed=pilot['cases'][variant]['passed'])
        (directory/'reference_support_timeline.json').write_text(json.dumps(timelines,indent=2)+'\n')
        evidence.extend([directory/'reference_support_timeline.json',directory/'report.json',directory/'evaluation_gate.json',baseline/'report.json',baseline/'evaluation_gate.json'])
    evidence.extend([root/'protocol.json',root/'pilot_summary.json'])
    result=dict(passed=all(checks.values()),checks=checks,failures=[k for k,v in checks.items() if not v],cases=cases,
        reference_missing_cells=probe['reference_missing_cells'],depth_frames=pilot['depth_frames'],training_steps=0,
        outward_gate_passed=pilot['feasibility_gate_passed'],
        scope='Actual flight with the same frozen model and an existing alternative candidate proposal. Not learning, teacher imitation, or swarm success. Lower/upper positions and headings/count are bundled; no height-only attribution.',
        evidence=[dict(path=str(p),sha256=sha(p)) for p in evidence])
    (root/'panorama_probe_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['evidence','cases','checks']},indent=2))
    for k,c in cases.items():print(k,json.dumps({n:c[n] for n in ['reference_support_measured_free_final','probe_finally_certified','probe_finally_reachable','selected_pose_height_range_m','selected_low_poses','selected_noncardinal_headings','outward_gate_passed']}))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    result=analyze(p.parse_args().root.resolve());raise SystemExit(0 if result['passed'] else 2)
