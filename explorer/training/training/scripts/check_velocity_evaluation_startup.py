#!/usr/bin/env python3
"""Real resident-world/evaluation coexistence gate; zero optimizer updates.

Hold the requested number of training worlds, start two independent 1-world
short evaluations, and verify the resident maps/physics/memory remain unchanged.
This is an interface/startup check, never a full coverage result.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
for entry in (ROOT/'training',ROOT/'third_party/OmniDrones'):sys.path.insert(0,str(entry))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    import torch,yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
    from racer_rmappo.velocity_timing import configure_native_timing
    from racer_rmappo.mid360_contract import configure_native_perception, configure_vehicle_geometry
    from racer_rmappo.isaac_process_runtime import create_isolated_simulation_app
    cfg=load_velocity_exploration_config(args.config)
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    configure_native_timing(isaac, cfg['timing'])
    isaac['control']['max_yaw_acceleration_rps2']=2.
    configure_native_perception(isaac, cfg)
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261200
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    configure_vehicle_geometry(vehicle, cfg)
    app=create_isolated_simulation_app(output/'isaac_runtime',role='resident_gate')
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import make_velocity_backend
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
    from racer_rmappo.velocity_evaluation_pause import pause_fingerprint,tensor_digest
    from racer_rmappo.evaluation_startup import NativeChildFailure,run_evaluation_with_startup_retry
    backend=None;result=dict(passed=False,optimizer_updates=0,complete_mission_test=False);exit_code=2
    try:
        backend=make_velocity_backend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),
            num_worlds=cfg['parallelism']['initial_worlds'])
        observation,critic=backend.reset()
        assert all(torch.isfinite(v).all() for v in observation.values())
        training=deepcopy(cfg);training['training']['output_dir']=str(output/'host_model')
        trainer=VelocityMAPPOTrainer(training,backend);checkpoint=trainer.save('checkpoint_random_u0.pt')
        (output/'host_model/run_manifest.json').write_text(json.dumps(dict(
            schema='resident_evaluation_startup_probe_v1', config=cfg,
            layout_config=str(ROOT/'configs/planned_site_preview.yaml'), layout_seed=layout['seed'],
            effective_isaac_config=isaac, complete_mission_test=False),indent=2)+'\n')
        assert trainer.update_index==0 and trainer.agent_transitions==0 and not trainer.optimizer.state
        torch.cuda.synchronize();torch.cuda.empty_cache()
        free_gib=torch.cuda.mem_get_info()[0]/1024**3
        if free_gib<float(cfg['training']['evaluation_min_free_vram_gib']):
            raise RuntimeError(f'insufficient resident evaluation margin: {free_gib:.2f} GiB')
        before=pause_fingerprint(backend,())
        weights=tensor_digest({'actor':trainer.actor.state_dict(),'critic':trainer.critic.state_dict()})
        reports=[];retry_events=[]
        def run_child(name,command):
            log=output/(name+'.log')
            with log.open('w') as stream:
                child=subprocess.run([str(v) for v in command],cwd=ROOT,env=dict(os.environ,
                    OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=stream,stderr=subprocess.STDOUT,timeout=300)
            if child.returncode:raise NativeChildFailure(name,child.returncode,log)
        for i,seed in enumerate((20261020,20261021)):
            dest=output/f'probe_map_{seed}.json'
            command=[ROOT/'training/scripts/run_navrl_isaac_python.sh',ROOT/'training/scripts/evaluate_velocity_exploration.py',
                '--config',args.config.resolve(),'--checkpoint',checkpoint,'--num-worlds','1','--single-mission',
                '--steps','5','--layout-seed',str(seed),'--seed','0','--output',dest]
            attempts=run_evaluation_with_startup_retry(run_child,f'evaluation_{i}',command,dest,
                attempts=2,retry_seconds=10.,on_retry=retry_events.append)
            report=json.loads(dest.read_text())
            assert report['passed'] and report['worlds']==1 and report['steps']==5
            assert pause_fingerprint(backend,())==before
            assert tensor_digest({'actor':trainer.actor.state_dict(),'critic':trainer.critic.state_dict()})==weights
            reports.append(dict(path=str(dest),seed=seed,steps=report['steps'],attempts=attempts,
                                valid_report=True,mission_success=report['mission']['success']))
            print('RESIDENT_EVALUATION_PROBE '+json.dumps(reports[-1]),flush=True)
        roots=[]
        for p in (output/'isaac_runtime').rglob('startup.json'):
            item=json.loads(p.read_text())
            if item.get('status')=='ready':roots.append(item['runtime_root'])
        assert len(roots)==3 and len(set(roots))==3
        result.update(passed=True,worlds=cfg['parallelism']['initial_worlds'],agents_per_world=cfg['scenario']['agents_per_world'],
            resident_free_vram_gib=free_gib,resident_state_unchanged=True,weights_and_optimizer_unchanged=True,
            valid_evaluation_processes=2,evaluations=reports,distinct_private_runtime_roots=roots,retry_events=retry_events)
        exit_code=0
    except BaseException:
        result['exception']=traceback.format_exc();traceback.print_exc()
    finally:
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print('EVALUATION_STARTUP_GATE '+json.dumps(result),flush=True)
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=exit_code)


if __name__=='__main__':main()
