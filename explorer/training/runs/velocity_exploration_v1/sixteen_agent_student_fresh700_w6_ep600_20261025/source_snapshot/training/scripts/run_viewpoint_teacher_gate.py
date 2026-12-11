#!/usr/bin/env python3
"""Full teacher validation, then at most two guided PPO integration updates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
WRAPPER=ROOT/'training/scripts/run_navrl_isaac_python.sh'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--teacher-validation-report',type=Path,
                        help='reuse an unchanged full teacher receipt after a PPO integration failure')
    parser.add_argument('--pilot-report',type=Path)
    args=parser.parse_args()
    output=args.output_dir.resolve();state_path=output/'gate_state.json'
    if state_path.exists():parser.error('gate output already exists')
    pilot=args.pilot_report or output/'pilot_2w_60s_v3.json'
    if not pilot.is_file() or not json.loads(pilot.read_text()).get('ready_for_imitation'):
        parser.error('the matching short native teacher pilot must pass first')
    import yaml
    from racer_rmappo.velocity_imitation import validate_teacher_receipt
    source_config=ROOT/'configs/exploration_velocity_three_agent_viewpoint_teacher_gate.yaml'
    config=output/'experiment.yaml'
    cfg=yaml.safe_load(source_config.read_text());cfg['training']['output_dir']=str(output/'train')
    config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    checkpoint=ROOT/'runs/velocity_exploration_v1/su17_reference_ab_20261017/baseline/train/checkpoint_final.pt'
    baseline=checkpoint.parents[1]/'generalization_60s.json'
    baseline_full=checkpoint.parents[1]/'trained_240s.json'
    snapshot=output/'source_snapshot';manifest={}
    files=list((ROOT/'training/racer_rmappo').rglob('*.py'))
    files += list((ROOT/'training/racer_rmappo/su17').glob('*.yaml'))
    files += [ROOT/'training/racer_rmappo/su17/SOURCE.json']
    files += [ROOT/'training/scripts'/name for name in ('probe_observed_viewpoint_teacher.py',
        'train_velocity_exploration.py','evaluate_velocity_exploration.py','plot_velocity_reward_breakdown.py',
        'plot_velocity_exploration_training.py','run_viewpoint_teacher_gate.py','run_navrl_isaac_python.sh')]
    files += [ROOT/'configs'/name for name in ('isaac_single.yaml','planned_site_preview.yaml','exploration_v3_vehicle.yaml')]
    for path in files:
        relative=path.relative_to(ROOT);target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target);manifest[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    protocol_names=('plan/experiment-protocol.md','plan/review/method-experiment-traceability.md',
                    'tables/table-schema.md','figures/data-manifest.md')
    protocol={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in protocol_names}
    protocol['source_checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (output/'protocol_manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    state=dict(status='running',phase='starting',pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),
        jobs=[],source_checkpoint=str(checkpoint),planned_additional_updates=2,ppo_worlds=48,agents_per_world=3,
        target_global_update=30,target_agent_transitions=1105920,
        condition='no PPO until full 8-world/240-second native teacher validation passes')

    def write():
        temp=state_path.with_suffix('.json.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_path)

    def run(name,command):
        log_path=output/(name+'.log')
        with log_path.open('w') as log:
            child=subprocess.Popen([str(c) for c in command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state.update(phase=name,child_pid=child.pid)
            state['jobs'].append(dict(name=name,pid=child.pid,log=str(log_path),command=[str(c) for c in command]));write()
            code=child.wait()
        state['jobs'][-1]['exit_code']=code;write()
        if code:raise RuntimeError(f'{name} exited {code}: {log_path}')

    write()
    try:
        full=(args.teacher_validation_report.resolve() if args.teacher_validation_report
              else output/'teacher_8w_240s_v3.json')
        if args.teacher_validation_report:
            validate_teacher_receipt(full,cfg['training_teacher'])
            state['reused_native_teacher_report']=str(full);write()
        else:
            run('teacher_full',[WRAPPER,ROOT/'training/scripts/probe_observed_viewpoint_teacher.py',
                '--config',config,'--teacher-config',config,'--num-worlds',8,'--steps',2400,'--layout-seed',20261020,
                '--stop-on-collision','--output',full])
        native=json.loads(full.read_text())
        b=json.loads(baseline_full.read_text())
        (output/'teacher_comparison.json').write_text(json.dumps(dict(
            baseline_checkpoint=str(checkpoint),layout_seed=20261020,
            baseline_coverage=b['metrics']['home_coverage'],teacher_coverage=native.get('metrics',{}).get('home_coverage'),
            teacher_behavior_checks=native.get('behavior_checks'),teacher_is_not_a_trained_PPO=True),indent=2)+'\n')
        try:
            receipt=validate_teacher_receipt(full,cfg['training_teacher'])
        except ValueError as exc:
            state.update(status='teacher_gate_failed',phase='teacher_gate_failed',reason=str(exc),ppo_started=False)
            return 0
        state['teacher_validation']=receipt;write()
        run('ppo_integration',[WRAPPER,ROOT/'training/scripts/train_velocity_exploration.py','--config',config,
            '--resume',checkpoint,'--num-worlds',48,'--max-updates',2,'--layout-seed',20261017,
            '--output-dir',output/'train','--record-diagnostics','--teacher-validation-report',full])
        run('student_without_teacher_60s',[WRAPPER,ROOT/'training/scripts/evaluate_velocity_exploration.py',
            '--config',config,'--isaac-config',snapshot/'configs/isaac_single.yaml',
            '--checkpoint',output/'train/checkpoint_final.pt','--num-worlds',8,'--steps',600,
            '--seed',0,'--layout-seed',20261021,'--output',output/'student_without_teacher_60s.json'])
        os.environ.setdefault('MPLCONFIGDIR','/tmp/racer_teacher_gate_mpl')
        for name,script in [('reward_breakdown','plot_velocity_reward_breakdown.py'),('training_plot','plot_velocity_exploration_training.py')]:
            run(name,['/home/lww4090/anaconda3/bin/python',ROOT/'training/scripts'/script,
                      output/'train/metrics.jsonl','--output',output/'figures'/(name+'.png')])
        student=json.loads((output/'student_without_teacher_60s.json').read_text())
        initial=json.loads(baseline.read_text())
        unchanged=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items())
        summary=dict(technical_pipeline_passed=True,source_unchanged=unchanged,
            baseline_60s=initial['metrics'],student_without_teacher_60s=student['metrics'],
            baseline_per_agent=initial['per_agent_metrics'],student_per_agent=student['per_agent_metrics'],
            interpretation='Only two additional PPO updates with teacher reward plus decaying imitation; integration verification, not a controlled attribution study or convergence claim.',
            no_teacher_action_or_goal_in_actor_inputs=True,long_training_started=False)
        (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        state.update(status='completed',phase='completed',source_unchanged=unchanged,ppo_started=True)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());traceback.print_exc()
    finally:
        state['finished_at']=datetime.now(timezone.utc).isoformat();write()
    return 0 if state['status'] in ('completed','teacher_gate_failed') else 1


if __name__=='__main__':raise SystemExit(main())
