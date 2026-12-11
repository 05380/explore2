from types import SimpleNamespace
import numpy as np
import pytest
from racer_rmappo.d455m_sensor import FixedBodyD455MSensor
from racer_rmappo.shared_depth import capture_synchronized_depth


def fixtures():
    calls=[];clock=[0,0.,0,0];sensors={};params={}
    for i,name in enumerate(('a','b')):
        s=FixedBodyD455MSensor.__new__(FixedBodyD455MSensor)
        s.cfg=dict(width=4,height=3,minimum_render_frames_per_capture=2,warmup_render_frames=8)
        s.prim_path='/'+name+'/camera';s.render_product_path='/render/'+name
        array=np.full((3,4),i+1.,dtype=np.float32)
        s.annotators={'distance_to_image_plane':SimpleNamespace(get_data=lambda a=array:a)}
        s.render_frame=lambda:calls.append('render')
        sensors[name]=s;params[name]=SimpleNamespace(get_data=lambda i=i:dict(cameraViewTransform=np.eye(4)+i))
    return sensors,params,calls,clock


def test_both_cameras_share_two_renders_and_keep_distinct_copied_depth():
    sensors,params,calls,clock=fixtures()
    r=capture_synchronized_depth(sensors,params,lambda:calls.append('render'),lambda:tuple(clock))
    assert calls==['render','render'] and r['physics_time_s']==0.
    assert r['sources']['a']['depth']['distance_to_image_plane'].mean()==1.
    assert r['sources']['b']['depth']['distance_to_image_plane'].mean()==2.
    sensors['a'].annotators['distance_to_image_plane'].get_data()[:]=99.
    assert r['sources']['a']['depth']['distance_to_image_plane'].mean()==1.


def test_read_does_not_render_and_single_capture_keeps_original_warmup():
    sensors,_,calls,_=fixtures();s=sensors['a']
    s.read_current_frame();assert not calls
    s.capture(1);assert len(calls)==2
    calls.clear();s.capture();assert len(calls)==8
    s.render_product_path=None
    with pytest.raises(RuntimeError,match='initialized'):s.read_current_frame()


def test_shared_capture_refuses_duplicate_products_or_missing_params():
    sensors,params,calls,clock=fixtures()
    with pytest.raises(ValueError,match='every camera'):
        capture_synchronized_depth(sensors,{'a':params['a']},lambda:None,lambda:tuple(clock))
    sensors['b'].render_product_path=sensors['a'].render_product_path
    with pytest.raises(ValueError,match='distinct'):
        capture_synchronized_depth(sensors,params,lambda:None,lambda:tuple(clock))
    assert not calls


def test_shared_capture_rejects_any_physics_advance():
    sensors,params,_,clock=fixtures()
    def bad_render():clock[0]+=1;clock[1]+=.0083333333
    with pytest.raises(RuntimeError,match='advanced physical time'):
        capture_synchronized_depth(sensors,params,bad_render,lambda:tuple(clock))


def test_shared_warmup_uses_largest_camera_requirement():
    sensors,params,calls,clock=fixtures();sensors['b'].cfg['minimum_render_frames_per_capture']=3
    r=capture_synchronized_depth(sensors,params,lambda:calls.append('render'),lambda:tuple(clock))
    assert r['render_frames']==3 and len(calls)==3
