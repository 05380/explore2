#!/usr/bin/env python3
"""Match reward-scale optimizer probes on one real native Isaac rollout.

This is an optimizer diagnostic, not a closed-loop exploration performance
comparison. Every arm starts with identical actor weights and empty Adam.
Critic output/return units are converted together to avoid an artificial value
unit mismatch. Absolute value clipping stays 0.2, as in the active config.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'training',ROOT/'third_party/OmniDrones'):
    sys.path.insert(0,str(path))


def atomic(path, data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def cpu_tree(value):
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    return value.detach().cpu() if hasattr(value,'detach') else value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-worlds',type=int,default=4)
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists() or (out/'rollout.pt').exists():
        parser.error('probe output already contains data')
    import torch
    import yaml
    from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config,resize_pinhole_intrinsics
    cfg=load_velocity_exploration_config(args.config)
    if cfg['training_teacher'].get('enabled') or cfg['scenario']['agents_per_world']!=2:
        parser.error('probe requires the nominal two-agent teacher-disabled configuration')
    isaac=yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())
    layout=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text());layout['seed']=20261200
    vehicle=yaml.safe_load((ROOT/'configs/exploration_v3_vehicle.yaml').read_text())
    isaac['scene'].update(size_m=[150.,150.,5.],flight_bounds_min_m=[-74.5,-74.5,.5],
        flight_bounds_max_m=[74.5,74.5,4.5],spawn_position_m=[0.,0.,1.5],obstacles=[])
    isaac['control'].update(control_hz=10.,physics_steps_per_action=12,max_yaw_acceleration_rps2=2.)
    isaac['sim']['rendering_dt']=.1;isaac['camera'].update(min_depth_m=.2,max_depth_m=10.)
    isaac['camera']=resize_pinhole_intrinsics(isaac['camera'],*cfg['camera']['simulation_render_resolution'])
    cfg['training']['output_dir']=str(out/'source_learner')
    cfg['ppo'].update(num_steps=256,recurrent_sequence_length=64)
    source_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    from omni.isaac.kit import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,anti_aliasing=0,fast_shutdown=False))
    from racer_rmappo.isaac_runtime import close_simulation_app_safely
    from racer_rmappo.native_trajectory import VehicleLimits
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
    from racer_rmappo.reward_scale_diagnostic import rescale_rollout_units,rescale_critic_head
    backend=None;code=2
    try:
        atomic(out/'progress.json',dict(status='building_native_worlds'))
        backend=VelocityExplorationIsaacBackend(cfg,isaac,layout,VehicleLimits.from_config(vehicle),num_worlds=args.num_worlds)
        learner=VelocityMAPPOTrainer(cfg,backend);learner.load(args.checkpoint)
        rate=learner.optimizer.param_groups[0]['lr']
        observation,critic=backend.reset()
        hidden=learner.actor.initial_hidden(args.num_worlds,2,backend.device)
        starts=torch.ones(args.num_worlds,2,dtype=torch.bool,device=backend.device)
        atomic(out/'progress.json',dict(status='sampling',worlds=args.num_worlds,agents=2,steps=256))
        batch,*_,sampling=learner.collect(observation,critic,hidden,starts)
        timing_before=backend.probe.timing.snapshot()
        assert backend.probe.timing.report()['valid']
        torch.save(cpu_tree(batch),out/'rollout.pt')
        reference_scale=float(cfg['reward']['total_scale'])
        assert reference_scale==.25
        normalized=(batch['advantages']-batch['advantages'].mean())/batch['advantages'].std(unbiased=False).clamp_min(1e-6)
        with torch.no_grad():
            first={k:v[0].float() if v.dtype!=torch.bool else v[0] for k,v in batch['observations'].items()}
            expected_action=learner.actor.step(first,batch['hidden'][0],deterministic=True)[0]
            first_critic={k:v[0].float() for k,v in batch['critic'].items()}
            reference_value=learner._critic(first_critic)
        rows=[];reference_parameters=None;repeat_difference=None
        cases=[('reference',.25),('quarter',.0625),('half',.125),('double',.5),('quadruple',1.),('reference_repeat',.25)]
        for name,scale in cases:
            atomic(out/'progress.json',dict(status='optimizer_probe',case=name,reward_scale=scale))
            settings=deepcopy(cfg);settings['reward']['total_scale']=scale
            settings['training']['output_dir']=str(out/name)
            settings['ppo'].update(learning_rate=rate,learning_rate_schedule='constant',update_epochs=1,num_minibatches=4)
            arm=VelocityMAPPOTrainer(settings,backend)
            arm.actor.load_state_dict(learner.actor.state_dict(),strict=True)
            arm.critic.load_state_dict(learner.critic.state_dict(),strict=True)
            assert not arm.optimizer.state
            factor=scale/reference_scale
            rescale_critic_head(arm.critic,factor)
            converted=rescale_rollout_units(batch,factor)
            with torch.no_grad():
                initial=arm.actor.step(first,batch['hidden'][0],deterministic=True)[0]
                torch.testing.assert_close(initial,expected_action,rtol=0,atol=0)
                torch.testing.assert_close(arm._critic(first_critic),reference_value*factor,rtol=2e-5,atol=2e-5)
            unit_adv=(converted['advantages']-converted['advantages'].mean())/converted['advantages'].std(unbiased=False).clamp_min(1e-6)
            torch.manual_seed(777);torch.cuda.manual_seed_all(777)
            metrics=arm.update(converted)
            with torch.no_grad():
                params=torch.cat([p.detach().reshape(-1) for p in arm.actor.parameters()])
                original=torch.cat([p.detach().reshape(-1) for p in learner.actor.parameters()])
                movement=float(torch.linalg.vector_norm(params-original))
                after_action=arm.actor.step(first,batch['hidden'][0],deterministic=True)[0]
                if name=='reference':reference_parameters=params.clone()
                if name=='reference_repeat':repeat_difference=float((params-reference_parameters).abs().max())
            row=dict(case=name,reward_scale=scale,critic_output_unit_factor=factor,
                normalized_advantage_max_difference=float((unit_adv-normalized).abs().max()),
                actor_parameter_delta_l2=movement,first_action_delta_max=float((after_action-expected_action).abs().max()),
                value_loss_in_reference_units=metrics['loss/value']/(factor*factor),
                **metrics)
            rows.append(row)
            print(json.dumps(row),flush=True)
            atomic(out/'partial_results.json',rows)
            del arm,params,original,converted
            torch.cuda.empty_cache()
        assert repeat_difference is not None and repeat_difference<1e-5
        assert timing_before==backend.probe.timing.snapshot()
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==source_hash
        result=dict(passed=True,scope='Matched real Isaac rollout optimizer diagnostic; NOT mission-performance or independent long-training A/B evidence.',
            source_checkpoint=str(args.checkpoint.resolve()),source_checkpoint_sha256=source_hash,
            reference_reward_scale=.25,worlds=args.num_worlds,agents=2,rollout_steps=256,
            agent_transitions=args.num_worlds*2*256,layout_seed=layout['seed'],
            ppo_epochs_per_case=1,minibatches_per_case=4,learning_rate=rate,
            identical_actor_initial_weights=True,critic_and_targets_rescaled_together=True,
            fresh_adam_in_every_case=True,absolute_value_clip_range=.2,
            reference_repeat_actor_max_parameter_difference=repeat_difference,sampling_metrics=sampling,cases=rows,
            diagnostic_only=True,production_reward_scale_unchanged=.25,
            source_checkpoint_update=learner.update_index,source_checkpoint_agent_transitions=learner.agent_transitions,
            physics_timing_snapshot=list(backend.probe.timing.snapshot()),physics_audit=backend.probe.timing.report(),
            physics_unchanged_during_optimizer_cases=True)
        atomic(out/'report.json',result)
        atomic(out/'progress.json',dict(status='completed',report=str(out/'report.json')))
        code=0
    except BaseException:
        error=traceback.format_exc();(out/'failure.txt').write_text(error)
        atomic(out/'progress.json',dict(status='failed',error=error));traceback.print_exc()
    finally:
        if backend is not None:backend.close()
        close_simulation_app_safely(app,hard_exit_after_shutdown=True,process_exit_code=code)


if __name__=='__main__':
    main()
