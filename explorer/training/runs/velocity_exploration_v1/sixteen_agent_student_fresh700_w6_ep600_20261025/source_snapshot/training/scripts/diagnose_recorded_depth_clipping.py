#!/usr/bin/env python3
"""Offline fixture ray analysis of recorded depth; NEVER a map or policy input.

Uses independently recorded static box geometry to test whether missing returns
are consistent with the renderer far clip. It does not change sensor range,
convert invalid pixels to free space, or establish real-camera validity semantics.
"""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training'))
from racer_rmappo.exploration_mapping import MapSpec,rotation_wxyz
from racer_rmappo.camera_projection import intrinsics_from_projection


def first_box_hits(origin,rays,centers,sizes):
    lower=centers-sizes/2;upper=centers+sizes/2
    delta_lo=lower[None,:,:]-origin;delta_hi=upper[None,:,:]-origin
    direction=rays[:,None,:]
    parallel=np.abs(direction)<1e-12
    a=np.divide(delta_lo,direction,out=np.full((len(rays),len(centers),3),-np.inf),where=~parallel)
    b=np.divide(delta_hi,direction,out=np.full_like(a,np.inf),where=~parallel)
    enter=np.maximum(np.minimum(a,b).max(axis=-1),0.)
    leave=np.maximum(a,b).min(axis=-1)
    outside_parallel=np.any(parallel&((delta_lo>0)|(delta_hi<0)),axis=-1)
    valid=(leave>=enter)&~outside_parallel
    hit=np.where(valid,enter,np.inf)
    index=hit.argmin(axis=-1)
    return hit[np.arange(len(rays)),index],index


def analyze(directory):
    report=json.loads((directory/'report.json').read_text())
    visibility=json.loads((directory/'flight_support_visibility.json').read_text())
    if not report['passed'] or report['task_config']['sensor']['kind']!='distance_to_image_plane':
        raise ValueError('requires completed axial-depth run')
    fixture=report['fixture_geometry']
    if not all(b['verified'] and b['type']=='Cube' for b in fixture):
        raise ValueError('diagnostic only supports verified static box fixtures')
    nominal_camera=report['config']['camera'];camera=dict(nominal_camera);mc=report['task_config']['map']
    with np.load(directory/report['frames'][0]['depth_evidence_path']) as first:
        camera.update(intrinsics_from_projection(first['render_camera_cameraProjection'],camera['width'],camera['height']))
    spec=MapSpec(tuple(mc['origin']),tuple(mc['shape']),mc['resolution'],mc['frame_id'])
    cells=[tuple(r['cell']) for r in visibility['unknown_support']];points=np.asarray([spec.center(c) for c in cells])
    if not cells:raise ValueError('no missing support cells to diagnose')
    # The native scene creates this visible ground as a box, top at z=0.
    ground=dict(name='ground',position_m=[0.,0.,-.05],size_m=[*report['config']['scene']['size_m'][:2],.1])
    boxes=fixture+[ground];centers=np.asarray([b['position_m'] for b in boxes]);sizes=np.asarray([b['size_m'] for b in boxes])
    forward=np.asarray(camera['forward_axis_body'],float);forward/=np.linalg.norm(forward)
    up=np.asarray(camera['up_axis_body'],float);up/=np.linalg.norm(up);right=np.cross(forward,up)
    near,far=camera['min_depth_m'],camera['max_depth_m'];stride=report['task_config']['sensor']['pixel_stride']
    counts=[Counter() for _ in cells];depths=[[] for _ in cells];objects=[Counter() for _ in cells]
    control_errors=[];control_examples=[];control_missing=0;clip_matches=True;examples=[]
    perturbed_min=float('inf');perturbed_within=0
    for frame in report['frames']:
        rot=rotation_wxyz(frame['orientation_wxyz']);origin=np.asarray(frame['position_m'])+rot@camera['mount_position_body_m']
        local=(points-origin)@rot;axial=local@forward;entries=[]
        for i in np.flatnonzero((axial>=near)&(axial<=far)):
            u=camera['fx']*float(local[i]@right)/axial[i]+camera['cx'];v=camera['cy']-camera['fy']*float(local[i]@up)/axial[i]
            if not (0<=u<camera['width'] and 0<=v<camera['height']):continue
            u=min(int(round(u/stride))*stride,((camera['width']-1)//stride)*stride)
            v=min(int(round(v/stride))*stride,((camera['height']-1)//stride)*stride)
            entries.append((int(i),u,v))
        with np.load(directory/frame['depth_evidence_path']) as data:
            actual_intrinsics=intrinsics_from_projection(data['render_camera_cameraProjection'],camera['width'],camera['height'])
            if any(abs(actual_intrinsics[k]-camera[k])>1e-6 for k in actual_intrinsics):
                raise ValueError('camera intrinsics changed during episode')
            raw=data['depth'];clip_matches &= np.allclose(data['render_camera_cameraNearFar'],[near,far],rtol=0,atol=1e-6)
            # At most five valid sampled pixels per frame validate the geometric predictor.
            for v,u in np.argwhere(np.isfinite(raw[::80,::80])&(raw[::80,::80]>=near)&(raw[::80,::80]<=far))[:5]:
                entries.append((-1,int(u)*80,int(v)*80))
            if not entries:continue
            rays=np.asarray([forward+(u-camera['cx'])/camera['fx']*right-(v-camera['cy'])/camera['fy']*up for _,u,v in entries])@rot.T
            hits,which=first_box_hits(origin,rays,centers,sizes)
            for (i,u,v),distance,box in zip(entries,hits,which):
                actual=float(raw[v,u])
                if i<0:
                    if np.isfinite(distance):
                        error=abs(actual-distance);control_errors.append(error)
                        if error>.05:control_examples.append(dict(frame=frame['stamp']['sequence'],pixel=[u,v],actual_depth_m=actual,predicted_depth_m=float(distance),error_m=float(error),predicted_object=boxes[int(box)]['name']))
                    else:control_missing+=1
                    continue
                offset_rays=np.asarray([forward+(u+du-camera['cx'])/camera['fx']*right-(v+dv-camera['cy'])/camera['fy']*up for du in (-2.,0.,2.) for dv in (-2.,0.,2.)])@rot.T
                jitter_hits,_=first_box_hits(origin,offset_rays,centers,sizes)
                perturbed_min=min(perturbed_min,float(jitter_hits.min()));perturbed_within+=int(np.count_nonzero(jitter_hits<=far))
                counts[i]['probed_views']+=1
                counts[i]['actual_nonfinite' if not np.isfinite(actual) else 'actual_finite']+=1
                cause='no_fixture_hit' if not np.isfinite(distance) else ('predicted_hit_beyond_far' if distance>far else 'predicted_hit_within_far')
                counts[i][cause]+=1
                if np.isfinite(distance):depths[i].append(float(distance));objects[i][boxes[int(box)]['name']]+=1
                if len(examples)<16:examples.append(dict(frame=frame['stamp']['sequence'],cell=list(cells[i]),pixel=[u,v],actual_depth_m=actual if np.isfinite(actual) else None,predicted_axial_hit_m=float(distance) if np.isfinite(distance) else None,cause=cause))
    rows=[dict(cell=list(c),center_m=spec.center(c).tolist(),counts=dict(n),predicted_first_hit_min_m=min(ds) if ds else None,predicted_first_hit_max_m=max(ds) if ds else None,first_hit_objects=dict(o)) for c,n,ds,o in zip(cells,counts,depths,objects)]
    result=dict(scope=__doc__,ray_intrinsics_source='recorded CameraParams including pixel-center principal point',
        configured_intrinsics={k:nominal_camera[k] for k in ('fx','fy','cx','cy')},rendered_intrinsics={k:camera[k] for k in ('fx','fy','cx','cy')},
        renderer_clipping_matches_config=bool(clip_matches),camera_range_m=[near,far],
        valid_return_controls=dict(count=len(control_errors),unexplained_missing_fixture_hits=control_missing,max_absolute_error_m=max(control_errors) if control_errors else None,p95_absolute_error_m=float(np.percentile(control_errors,95)) if control_errors else None,
            errors_over_5cm=len(control_examples),worst_examples=sorted(control_examples,key=lambda r:r['error_m'],reverse=True)[:12]),
        unknown_support=rows,examples=examples,
        target_ray_two_pixel_perturbation=dict(min_predicted_hit_m=perturbed_min if np.isfinite(perturbed_min) else None,predicted_hits_within_range=perturbed_within,scope='static fixture geometric sensitivity only, not additional sensor measurements'),all_probed_missing_returns_consistent_with_far_clip=all(n['probed_views']>0 and n['actual_nonfinite']==n['predicted_hit_beyond_far']==n['probed_views'] for n in counts),
        sensor_modified=False,map_modified=False,real_camera_semantics_validated=False,
        source_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in ['report.json','flight_support_visibility.json']})
    (directory/'depth_clipping_diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    print(json.dumps(analyze(args.directory),indent=2))
