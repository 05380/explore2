#!/usr/bin/env python3
"""Freeze a candidate-proposal-only, real-flight C1b panorama comparison."""
import argparse,copy,hashlib,json,shutil,time
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(output):
    parent=ROOT/'runs/exploration_v3/c1b_straight10_20261008_pilot'
    assert json.loads((parent/'verification.json').read_text())['passed']
    old=json.loads((parent/'protocol.json').read_text())
    reference=json.loads((parent/'straight__after_greedy/report.json').read_text())
    changes=[p for p,h in reference['source_sha256'].items() if p.endswith('.py') and sha(ROOT/p)!=h]
    if changes:raise ValueError('execution code changed: '+str(changes))
    base=yaml.safe_load((parent/'frozen/training/configs/c1b_straight_greedy.yaml').read_text())
    task=copy.deepcopy(base)
    task['mission']['active_observation']=dict(selection='spatial_panorama_v1',max_positions=8,max_views=56,subvoxel_offset_fraction=.48)
    # Keep sensor, map prior, reward, actor dimensions, planner and all timing fixed.
    reduced=lambda t:{k:v for k,v in t.items() if k not in ('mission','comparison','diagnostic_scope')}
    assert reduced(task)==reduced(base)
    assert {k:v for k,v in task['mission'].items() if k!='active_observation'}=={k:v for k,v in base['mission'].items() if k!='active_observation'}
    spec=copy.deepcopy(old['suite'])
    spec.pop('reference_reports_sha256',None)
    spec.update(scope='Observed-map panorama candidate proposal versus local_move_scan_v1 on identical 10x8 m scene. Lower/upper positions and oblique headings are bundled; not a pure height-only ablation.',
        hypothesis='Different safe heights/headings may measure missing clearance support and enable physical outward exploration; predicted visibility alone is not evidence.',
        comparison_reference=str(parent),training_steps=0,
        comparison_scope='Frozen 3840-step model transfer across candidate proposals, plus a rule feasibility baseline. No new training or learning-effect claim.',
        maximum_new_native_runs=3,maximum_new_decisions=288)
    spec['reference_reports_sha256']={str(p):sha(p) for p in sorted(parent.glob('*/report.json'))}
    import sys
    sys.path.insert(0,str(ROOT/'training'))
    from racer_rmappo.exploration_mapping import MapSpec,UNKNOWN
    from racer_rmappo.exploration_planning import clearance_offsets
    from racer_rmappo.native_trajectory import VehicleLimits
    m=base['map'];grid=MapSpec(tuple(m['origin']),tuple(m['shape']),m['resolution'],m['frame_id'])
    probe=[1.25,.25,reference['episodes'][0]['initial_position_m'][2]];cell=grid.index(probe)
    clearance=VehicleLimits.from_config(reference['vehicle']).obstacle_center_distance+base['planning']['tracking_margin_m']
    indices=np.array(cell)+np.array(clearance_offsets(grid.resolution,clearance,base['planning']['clearance_mode']))
    with np.load(parent/'straight__after_greedy/final_map.npz') as data:missing=indices[data['state'][tuple(indices.T)]==UNKNOWN].tolist()
    assert len(missing)==8
    spec['support_diagnostic']=dict(probe_position_m=probe,probe_cell=list(cell),reference_missing_cells=missing,
        success='All eight reference cells sensor-measured FREE, whole probe cell safe and reachable, plus actually reached/observed new cells. Outward gate stays separate.',
        feeds_policy=False)
    output.mkdir(parents=True,exist_ok=False);frozen=output/'frozen/training';(frozen/'training').mkdir(parents=True)
    for folder in ['racer_rmappo','scripts']:
        shutil.copytree(ROOT/'training'/folder,frozen/'training'/folder,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',frozen/'configs');(frozen/'third_party').symlink_to((ROOT/'third_party').resolve(),target_is_directory=True)
    for mode in ['greedy','categorical']:
        variant=copy.deepcopy(task);variant['comparison'].update(network_action_mode=mode,action_sampling_seed=29,scope=spec['comparison_scope'])
        variant['diagnostic_scope']=spec['scope']
        (frozen/'configs'/f'c1b_panorama_{mode}.yaml').write_text(yaml.safe_dump(variant,sort_keys=False))
    shutil.copy2(parent/'after_policy.pt',output/'after_policy.pt')
    planned=[dict(case='panorama_10x8',variant=v,name='panorama__'+v,checkpoint=None if v=='rule' else 'after',
        config='c1b_panorama_'+('categorical' if v=='after_sampled' else 'greedy')+'.yaml') for v in ['rule','after_greedy','after_sampled']]
    (output/'suite.yaml').write_text(yaml.safe_dump(spec,sort_keys=False))
    manifest={str(p.relative_to(frozen)):sha(p) for folder in ['training/racer_rmappo','training/scripts','configs'] for p in sorted((frozen/folder).rglob('*')) if p.is_file()}
    (output/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    protocol=dict(schema='c1b_panorama_probe_v1',created_unix_s=time.time(),parent=str(parent),parent_verification_sha256=sha(parent/'verification.json'),
        suite=spec,suite_sha256=sha(output/'suite.yaml'),base_task=task,baseline_task=base,
        source_manifest_sha256=sha(output/'source_manifest.json'),checkpoints=dict(after=dict(source=str(parent/'after_policy.pt'),file='after_policy.pt',sha256=sha(output/'after_policy.pt'))),
        planned=planned,runtime_changes_from_parent=changes,intentional_task_changes=['mission.active_observation'],training_steps=0)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),runs=3,steps_each=96,runtime_changes=changes,reference_missing_cells=8),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    prepare(p.parse_args().output.resolve())
