"""Shared render cycle, separate fixed-body cameras and copied source evidence."""
import numpy as np
from .d455m_sensor import FixedBodyD455MSensor


def capture_synchronized_depth(sensors,params,render_frame,clock_snapshot,*,warmup_frames=1):
    if not sensors or set(sensors)!=set(params):raise ValueError('every camera needs its own CameraParams annotator')
    paths=[s.render_product_path for s in sensors.values()]
    if any(not p for p in paths) or len(set(paths))!=len(paths):raise ValueError('camera render products must be initialized and distinct')
    prims=[s.prim_path for s in sensors.values()]
    if len(set(prims))!=len(prims):raise ValueError('camera prims must be distinct')
    if type(warmup_frames) is not int or warmup_frames<1:raise ValueError('positive warmup frame count required')
    before=clock_snapshot()
    frames=max(warmup_frames,max(int(s.cfg.get('minimum_render_frames_per_capture',1)) for s in sensors.values()))
    for _ in range(frames):render_frame()
    result={}
    for source,sensor in sensors.items():
        raw=sensor.read_current_frame()
        copied={k:np.asarray(v).copy() for k,v in params[source].get_data().items() if np.asarray(v).dtype.kind in 'biufUS'}
        result[source]=dict(depth=raw,render_params=copied,camera_prim_path=sensor.prim_path,render_product_path=sensor.render_product_path)
    if clock_snapshot()!=before:raise RuntimeError('shared depth capture advanced physical time/control')
    return dict(physics_time_s=before[1],render_frames=frames,sources=result)


class SharedDepthCameras:
    def __init__(self,camera_cfg,body_paths,simulation_context,render_frame,clock_snapshot):
        self.sensors={};self.params={};self.render_frame=render_frame;self.clock_snapshot=clock_snapshot
        try:
            for source,path in body_paths.items():
                self.sensors[source]=FixedBodyD455MSensor(camera_cfg,path,simulation_context)
        except BaseException:
            self.close();raise

    def initialize(self):
        import omni.replicator.core as rep
        before=self.clock_snapshot()
        try:
            for source,sensor in self.sensors.items():
                sensor.initialize();sensor.render_frame=self.render_frame
                annotator=rep.AnnotatorRegistry.get_annotator('CameraParams',device='cpu')
                self.params[source]=annotator;annotator.attach(sensor.render_product_path)
            if self.clock_snapshot()!=before:raise RuntimeError('camera initialization stepped shared physics')
        except BaseException:
            self.close();raise

    def capture(self,warmup_frames=1):
        return capture_synchronized_depth(self.sensors,self.params,self.render_frame,self.clock_snapshot,warmup_frames=warmup_frames)

    def close(self):
        errors=[]
        for source,ann in self.params.items():
            path=self.sensors[source].render_product_path
            if path:
                try:ann.detach([path])
                except Exception as error:errors.append(error)
        self.params.clear()
        for sensor in self.sensors.values():
            try:sensor.close()
            except Exception as error:errors.append(error)
        self.sensors.clear()
        if errors:raise RuntimeError('shared camera cleanup failed: '+str(errors))
