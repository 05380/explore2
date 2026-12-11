#!/usr/bin/env python3
"""Native partial-reset camera publication probe; no PPO or exploration claims.

Test supported transform publication calls without stepping physical time.
Each reset is isolated; other worlds keep their measured states and cameras.
"""
import argparse,copy,hashlib,json,sys,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(p))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import yaml
    cfg=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion_isaac.yaml').read_text())
    task=yaml.safe_load((ROOT/'configs/exploration_v5_task_completion.yaml').read_text())
    cfg['scene']['obstacles']=copy.deepcopy(task['scene_override']['obstacles'])
    cfg['scene']['spawn_position_m']=task['scene_override']['spawn_position_m']
    cfg['scene']['obstacles'].append(dict(name='ResetDepthFixture',position_m=[3.,0.,2.5],size_m=[.1,1.,1.]))
    report=dict(scope=__doc__,passed=False,config=cfg,modes=[],ppo_updates=0,checks={});probe=None;code=2
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    try:
        import torch,omni.physx
        from racer_rmappo.isaac_vector_probe import IsaacVectorProbe
        from racer_rmappo.native_trajectory import VehicleLimits
        from racer_rmappo.exploration_mapping import rotation_wxyz
        limits=VehicleLimits.from_config(yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text()))
        probe=IsaacVectorProbe(cfg,limits,4);probe.synchronize_joint_reset()
        camera=cfg['camera'];kind=task['sensor']['kind']
        def capture(label):
            before=probe.state().cpu().numpy();clock=probe.timing.snapshot();raw=probe.depth.capture(8)
            assert np.array_equal(before,probe.state().cpu().numpy()) and probe.timing.snapshot()==clock
            rows=[];depths=[]
            for i,name in enumerate(probe.ids):
                src=raw['sources'][name];pose=before[i];rotation=rotation_wxyz(pose[3:7]);world=np.linalg.inv(src['render_params']['cameraViewTransform'].reshape(4,4))
                expected=pose[:3]+rotation@camera['mount_position_body_m'];forward=rotation@camera['forward_axis_body']
                depth=src['depth'][kind].numpy().copy();depths.append(depth)
                np.savez_compressed(a.output/f'{label}_{name}.npz',depth=depth,state=pose,**{'render_camera_'+k:v for k,v in src['render_params'].items()})
                rows.append(dict(env_id=name,position_error_m=float(np.linalg.norm(world[3,:3]-expected)),
                    forward_error_rad=float(np.arccos(np.clip(-world[2,:3]@forward,-1,1))),
                    center_depth_m=float(np.median(depth[178:182,318:322])) if np.isfinite(depth[178:182,318:322]).all() else None))
            return rows,depths
        def hold_measured():
            rows=probe.telemetry_batch();refs=[]
            for row in rows:
                r=SimpleNamespace(position=np.asarray(row['position_m']),velocity=np.zeros(3),acceleration=np.zeros(3),yaw=row['yaw_rad'],yaw_rate=0.)
                refs.append(SimpleNamespace(sample=lambda t,r=r:r))
            return probe.step_trajectories(refs)
        interface=omni.physx.get_physx_interface()
        modes=[('flush_only',lambda:None),('publish_fast',lambda:interface.update_transformations(True,False,False)),
            ('publish_usd',lambda:interface.update_transformations(False,True,False))]
        for name,publish in modes:
            # Fixture teleport before the reset test; one controlled interval
            # establishes a renderer baseline. Never used as training data.
            idx=torch.tensor([0],device=probe.device);pos=probe.spawn[[0]]+probe.origins[[0]]+torch.tensor([[.65,.35,0.]],device=probe.device)
            q=torch.tensor([[[np.cos(.35),0.,0.,np.sin(.35)]]],device=probe.device,dtype=torch.float32)
            probe.drone.set_world_poses(pos[:,None,:],q,env_indices=idx)
            vel=torch.zeros((4,1,6),device=probe.device);vel[1:,0,1]=.1
            probe.drone.set_velocities(vel,env_indices=torch.arange(4,device=probe.device));probe.sim._physics_sim_view.flush()
            hold_measured();before_rows,before_depth=capture(name+'_before')
            before=probe.state().cpu().numpy();clock=probe.timing.snapshot()
            probe.reset_indices([0]);publish();after_reset=probe.state().cpu().numpy()
            after_rows,after_depth=capture(name+'_after');after=probe.state().cpu().numpy()
            expected_depth=3.-.05-float(camera['mount_position_body_m'][0])
            checks=dict(before_cameras_aligned=all(r['position_error_m']<=1e-5 and r['forward_error_rad']<=1e-5 for r in before_rows),
                no_physics_advance=probe.timing.snapshot()==clock,other_physical_states_exact=np.array_equal(before[1:],after[1:]),
                rendering_keeps_reset_state=np.array_equal(after_reset,after),
                all_cameras_aligned=all(r['position_error_m']<=1e-5 and r['forward_error_rad']<=1e-5 for r in after_rows),
                other_depth_exact=all(np.array_equal(x,y,equal_nan=True) for x,y in zip(before_depth[1:],after_depth[1:])),
                reset_depth_fixture=after_rows[0]['center_depth_m'] is not None and abs(after_rows[0]['center_depth_m']-expected_depth)<.02,
                other_worlds_were_moving=bool(np.linalg.norm(before[1:,7:10],axis=1).min()>.005))
            row=dict(mode=name,passed=all(checks.values()),checks=checks,before=before_rows,after=after_rows,physics_time_s=clock[1])
            report['modes'].append(row);print('RESET_CAMERA_MODE='+json.dumps(row),flush=True)
        report['physics_timing']=probe.timing.report();report['passed']=any(r['passed'] for r in report['modes']);code=0 if report['passed'] else 2
    except BaseException:
        report['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*sorted((ROOT/'training/racer_rmappo').glob('*.py'))]}
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if probe is not None:probe.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':main()
