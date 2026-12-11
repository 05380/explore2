import numpy as np
import pytest
from racer_rmappo.camera_projection import usd_aperture_offsets_mm,intrinsics_from_projection


def test_recorded_camera_params_exposes_old_half_pixel_error():
    # Actual Isaac 2023.1 CameraParams saved in the 360-second corridor run.
    p=np.array([[1.804049964775045,0,0,0],[0,3.2071999373778577,0,0],
                [-.0015624999068677425,-.002777777638079402,.041666667313418455,-1],
                [0,0,.20833333656709227,0]])
    actual=intrinsics_from_projection(p,640,360)
    assert actual['fx']==pytest.approx(577.295988728)
    assert actual['fy']==pytest.approx(577.295988728)
    assert actual['cx']==pytest.approx(320.)
    assert actual['cy']==pytest.approx(179.)
    assert abs(actual['cx']-319.5)>.49 and abs(actual['cy']-179.5)>.49


def test_centered_pixel_intrinsics_require_zero_usd_aperture_shift():
    camera=dict(width=640,height=360,fx=577.296,fy=577.296,cx=319.5,cy=179.5)
    assert usd_aperture_offsets_mm(camera,24.)==(0.,0.)
    p=np.zeros((4,4));p[0,0]=2*camera['fx']/640;p[1,1]=2*camera['fy']/360;p[2,3]=-1
    actual=intrinsics_from_projection(p,640,360)
    for key in ('fx','fy','cx','cy'):assert actual[key]==pytest.approx(camera[key])


def test_projection_rejects_wrong_matrix_convention():
    with pytest.raises(ValueError,match='CameraParams'):
        intrinsics_from_projection(np.eye(4),640,360)


def test_sensor_rejects_incompatible_projection_convention_label():
    from racer_rmappo.d455m_sensor import validate_d455m_config
    with pytest.raises(ValueError,match='projection_convention'):
        validate_d455m_config({'projection_convention':'legacy_corner_coordinates'})
