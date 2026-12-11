"""Pixel-center intrinsics for the row-vector Isaac CameraParams projection.

Pixel (0,0) denotes the center of the first pixel. A centered W by H image has
principal point ((W-1)/2, (H-1)/2). USD aperture shifts have opposite horizontal
and vertical signs after converting from camera NDC to image coordinates.
"""
import math
import numpy as np


def usd_aperture_offsets_mm(camera, focal_length_mm):
    focal=float(focal_length_mm)
    x=(float(camera['width'])/2-.5-float(camera['cx']))*focal/float(camera['fx'])
    y=(float(camera['cy'])-float(camera['height'])/2+.5)*focal/float(camera['fy'])
    if not math.isfinite(x+y) or focal<=0:
        raise ValueError('invalid camera aperture offsets')
    return x,y


def intrinsics_from_projection(projection,width,height):
    p=np.asarray(projection,dtype=float).reshape(4,4)
    if not np.isfinite(p).all() or not np.isclose(p[2,3],-1.,rtol=0,atol=1e-8):
        raise ValueError('expected row-vector perspective CameraParams projection')
    return dict(fx=float(p[0,0]*width/2),fy=float(p[1,1]*height/2),
                cx=float((1-p[2,0])*width/2-.5),cy=float((1+p[2,1])*height/2-.5))
