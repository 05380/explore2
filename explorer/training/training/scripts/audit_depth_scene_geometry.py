#!/usr/bin/env python3
"""Diagnostic reference ray intersections against audited Isaac scene primitives.

Uses scene truth ONLY to explain recorded sensor returns. Never fills a policy
map, generates candidate actions, or produces training rewards. Curved USD
meshes are tessellated, so analytic surface intersections are approximate.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
from racer_rmappo.exploration_mapping import rotation_wxyz
from racer_rmappo.depth_returns import classify_depth_returns, MISS, INVALID


def primitive_hits(origin, directions, obstacle):
    """Return first forward surface t with ray = origin + t*direction (axial t)."""
    center = np.asarray(obstacle['position_m'], dtype=float)
    half = np.asarray(obstacle['size_m'], dtype=float)/2
    shape = obstacle.get('shape', 'box')
    p = origin-center
    eps = 1e-12
    if shape == 'box':
        parallel = np.abs(directions)<eps
        with np.errstate(divide='ignore', invalid='ignore'):
            a = (-half-p)/directions
            b = (half-p)/directions
        lo = np.where(parallel, -np.inf, np.minimum(a,b)).max(axis=1)
        hi = np.where(parallel, np.inf, np.maximum(a,b)).min(axis=1)
        outside_parallel = (parallel & (np.abs(p)>half)).any(axis=1)
        t = np.where(lo>eps, lo, hi)
        return np.where((hi>=lo)&(t>eps)&~outside_parallel, t, np.inf)
    if shape == 'sphere':
        q, d = p/half, directions/half
        aa = (d*d).sum(axis=1);bb = 2*(q*d).sum(axis=1);cc = (q*q).sum()-1
        disc = bb*bb-4*aa*cc
        root = np.sqrt(np.maximum(disc,0))
        near, far = (-bb-root)/(2*aa), (-bb+root)/(2*aa)
        t = np.where(near>eps, near, far)
        return np.where((disc>=0)&(t>eps), t, np.inf)
    if shape == 'cylinder':
        q, d = p[:2]/half[:2], directions[:,:2]/half[:2]
        aa = (d*d).sum(axis=1);bb = 2*(q*d).sum(axis=1);cc = (q*q).sum()-1
        disc = bb*bb-4*aa*cc
        result = np.full(len(directions),np.inf)
        with np.errstate(divide='ignore',invalid='ignore'):
            for sign in (-1,1):
                t = (-bb+sign*np.sqrt(np.maximum(disc,0)))/(2*aa)
                z = p[2]+t*directions[:,2]
                valid = (aa>eps)&(disc>=0)&(t>eps)&(np.abs(z)<=half[2])
                result = np.minimum(result,np.where(valid,t,np.inf))
                t = (sign*half[2]-p[2])/directions[:,2]
                xy = p[:2]+t[:,None]*directions[:,:2]
                valid = (np.abs(directions[:,2])>eps)&(t>eps)&(((xy/half[:2])**2).sum(axis=1)<=1)
                result = np.minimum(result,np.where(valid,t,np.inf))
        return result
    raise ValueError(f'Unsupported scene primitive {shape}')


def reference_depths(position, quaternion, camera, obstacles, stride=8):
    u,v = np.meshgrid(np.arange(0,camera['width'],stride),np.arange(0,camera['height'],stride))
    rotation = rotation_wxyz(quaternion)
    forward = np.asarray(camera['forward_axis_body'],float)
    up = np.asarray(camera['up_axis_body'],float)
    right = np.cross(forward,up)
    body_directions = (forward[None,:]+((u.ravel()-camera['cx'])/camera['fx'])[:,None]*right
                       -((v.ravel()-camera['cy'])/camera['fy'])[:,None]*up)
    directions = body_directions@rotation.T
    origin = np.asarray(position)+rotation@camera['mount_position_body_m']
    distances = np.stack([primitive_hits(origin,directions,o) for o in obstacles],axis=1)
    labels = np.argmin(distances,axis=1)
    return distances[np.arange(len(distances)),labels], labels


def audit(directory):
    report=json.loads((directory/'report.json').read_text())
    camera=report['config']['camera'];scene=report['config']['scene']
    obstacles=scene['obstacles']+[dict(name='ground',shape='box',position_m=[0,0,-.05],
                                     size_m=[*scene['size_m'][:2],.1])]
    stride=report['task_config']['sensor']['pixel_stride']
    if report['task_config']['sensor']['kind']!='distance_to_image_plane':
        raise ValueError('This diagnostic requires axial recorded depths')
    lo,hi=camera['min_depth_m'],camera['max_depth_m']
    rows=[];totals=Counter();errors=[];hits=Counter()
    for frame in report['frames']:
        with np.load(directory/frame['depth_evidence_path']) as d:
            expected,labels=reference_depths(d['position'],d['orientation_wxyz'],camera,obstacles,stride)
            actual=d['depth'][::stride,::stride].ravel()
        ref_valid=np.isfinite(expected)&(expected>=lo)&(expected<=hi)
        measured=np.isfinite(actual)&(actual>=lo)&(actual<=hi)
        both=ref_valid&measured
        error=np.abs(expected[both]-actual[both])
        errors.extend(error.tolist())
        classes=classify_depth_returns(actual,camera)
        counts=dict(confirmed_miss=int((classes==MISS).sum()), invalid_measurement=int((classes==INVALID).sum()),
            miss_with_reference_obstacle_in_range=int(((classes==MISS)&ref_valid).sum()),
            pixels=len(actual),valid_measured=int(measured.sum()),reference_in_range=int(ref_valid.sum()),
            both_in_range=int(both.sum()),missing_reference_in_range=int((ref_valid&~measured).sum()),
            unexpected_measured=int((~ref_valid&measured).sum()),
            non_hit_reference_beyond_far=int((~measured&np.isfinite(expected)&(expected>hi)).sum()),
            non_hit_reference_no_surface=int((~measured&~np.isfinite(expected)).sum()),
            non_hit_reference_before_near=int((~measured&(expected<lo)).sum()))
        totals.update(counts)
        for i in labels[both]:hits[obstacles[i]['name']]+=1
        rows.append(dict(sequence=frame['stamp']['sequence'],time_s=frame['stamp']['time_s'],**counts,
            median_abs_error_m=float(np.median(error)) if len(error) else None,
            p95_abs_error_m=float(np.percentile(error,95)) if len(error) else None))
    invalid=totals['pixels']-totals['valid_measured']
    result=dict(scope=__doc__,frames=len(rows),pixel_stride=stride,counts=dict(totals),
        non_hit_explained_by_out_of_range_or_no_surface_fraction=(totals['non_hit_reference_beyond_far']+totals['non_hit_reference_no_surface'])/max(invalid,1),
        reference_in_range_recall=totals['both_in_range']/max(totals['reference_in_range'],1),
        valid_depth_median_abs_error_m=float(np.median(errors)) if errors else None,
        valid_depth_p95_abs_error_m=float(np.percentile(errors,95)) if errors else None,
        matched_surface_counts=dict(hits),map_modified=False,policy_input=False,
        limitations='Analytic primitives approximate tessellated rendered surfaces; small silhouettes/edge differences are expected. This is not real sensor calibration.')
    (directory/'depth_scene_geometry_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (directory/'depth_scene_geometry_frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    audit(parser.parse_args().directory)
