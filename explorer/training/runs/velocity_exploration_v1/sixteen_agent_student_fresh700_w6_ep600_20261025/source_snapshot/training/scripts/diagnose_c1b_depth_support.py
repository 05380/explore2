#!/usr/bin/env python3
"""Offline measured-depth explanation; fixture faces never feed the policy."""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
if not (ROOT/'training/racer_rmappo').is_dir():
    ROOT=Path(__file__).resolve().parent.parent/'frozen/training'
assert (ROOT/'training/racer_rmappo').is_dir()
sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec, project_depth, FREE, UNKNOWN, OCCUPIED
from racer_rmappo.exploration_planning import clearance_offsets
from racer_rmappo.native_trajectory import VehicleLimits


def diagnose(root):
    protocol=json.loads((root/'protocol.json').read_text());results={}
    for item in protocol['planned']:
        directory=root/item['name'];report=json.loads((directory/'report.json').read_text())
        gate=json.loads((directory/'evaluation_gate.json').read_text());assert gate['passed']
        assert hashlib.sha256((directory/'report.json').read_bytes()).hexdigest()==gate['report_sha256']
        wall=next(x for x in report['task_config']['scene_override']['obstacles'] if x['name']=='room_east_west_positive')
        east_surface=wall['position_m'][0]-wall['size_m'][0]/2
        frames=hits_total=valid_total=0;first=None
        for frame in report['frames']:
            with np.load(directory/frame['depth_evidence_path']) as saved:
                _,ends=project_depth(saved['depth'],saved['position'],saved['orientation_wxyz'],report['config']['camera'],
                    report['task_config']['sensor']['kind'],report['task_config']['sensor']['pixel_stride'])
            hits=int(np.sum((np.abs(ends[:,0]-east_surface)<.025)&(np.abs(ends[:,1]-wall['position_m'][1])<=wall['size_m'][1]/2)&(np.abs(ends[:,2]-wall['position_m'][2])<=wall['size_m'][2]/2)))
            valid_total+=len(ends);hits_total+=hits;frames+=bool(hits)
            if hits and first is None:first=frame['stamp']['time_s']
        mc=report['task_config']['map'];spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
        with np.load(directory/'final_map.npz') as data:state=data['state'].copy()
        limits=VehicleLimits.from_config(report['vehicle']);clearance=limits.obstacle_center_distance+report['task_config']['planning']['tracking_margin_m']
        # Fixed map-only question: what still prevents the next east grid cell?
        probe=[1.25,.25,report['episodes'][0]['initial_position_m'][2]];cell=spec.index(probe)
        support=np.asarray(cell)+np.array(clearance_offsets(spec.resolution,clearance,report['task_config']['planning']['clearance_mode']))
        assert np.all(support>=0) and np.all(support<spec.shape)
        values=state[tuple(support.T)];unknown=support[values==UNKNOWN]
        zhist=collections.Counter(float(spec.center(c)[2]) for c in unknown)
        results[item['variant']]=dict(east_wall_inner_face_x_m=east_surface,frames_with_east_face_returns=frames,
            east_face_return_rays=hits_total,total_valid_rays=valid_total,first_east_face_frame_time_s=first,
            final_fixed_probe_position_m=probe,probe_is_executed_goal=False,probe_cell=list(cell),
            required_support_cells=len(support),unknown_support_cells=len(unknown),occupied_support_cells=int(np.sum(values==OCCUPIED)),
            support_unknown_by_height_m=dict(sorted(zhist.items())),
            report_sha256=gate['report_sha256'])
    result=dict(passed=True,source='recorded, independently audited raw Isaac depth and final observed maps',
        scope='Offline face-hit counts use the fixture only to classify measured endpoints. A fixed unexecuted probe illustrates whole-voxel support, not an achievable trajectory or a policy input.',cases=results)
    (root/'depth_support_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(root=str(root),**result),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',type=Path,nargs='+')
    for root in p.parse_args().roots:diagnose(root.resolve())
