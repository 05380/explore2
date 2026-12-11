#!/usr/bin/env python3
"""Read-only status for a managed paired Isaac collector run."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);args=p.parse_args()
root=args.directory;r=json.loads((root/'driver_status.json').read_text())
result=dict(status=r['status'],stage=r.get('stage'),driver_pid=r['pid'],
 started_stages=len(r['stages']),finished_stages=sum(s.get('exit_code') is not None for s in r['stages']))
for key in ('planned_steps_per_arm','new_course_steps','historical_source_steps','weights_only_transfer','training_rule_guidance'):
 if key in r:result[key]=r[key]
# Keep the last saved training result visible while its audit/evaluation runs.
# Use protocol order, not modification times or an audit_... directory guess.
stage_names=[s['name'] for s in r['stages']]+r.get('stage','').split('+')
training_stage=next((name for name in reversed(stage_names)
 if (root/name/'summary.json').exists() or (root/name/'run_status.json').exists()),None)
if training_stage is not None:
 directory=root/training_stage
 status=directory/'summary.json' if (directory/'summary.json').exists() else directory/'run_status.json'
 log=root/(training_stage+'.log')
 if status.exists():
  train=json.loads(status.read_text());result.update(training_stage=training_stage,
   training_status=train.get('status'),saved_training_steps=train.get('completed_steps',0),
   cumulative_train_steps=train.get('cumulative_train_steps',train.get('initial_train_steps',0)+train.get('completed_steps',0)),
   initial_train_steps=train.get('initial_train_steps',0),planned_additional_steps=train.get('collection',{}).get('total_steps'),saved_policy_updates=train.get('policy_version',0),latest_checkpoint=train.get('latest_checkpoint'),
   measured_sampling_steps_per_second=train.get('performance',{}).get('samples_per_collection_second'),
   counts_at_latest_checkpoint=train.get('totals'),swarm_training=train.get('collection',{}).get('swarm_training'))
  if train.get('updates') and 'guidance_coefficient' in train['updates'][-1]:
   result['latest_guidance_update']={k:train['updates'][-1][k] for k in ('guidance_coefficient','teacher_choice_count','teacher_nll_before','teacher_nll_after','teacher_actions_executed')}
   for k in ('exact_choice_kl_after','guidance_kl_guard_active','guidance_kl_backtracks','guidance_kl_stopped'):
    if k in train['updates'][-1]:result['latest_guidance_update'][k]=train['updates'][-1][k]
  origin=train.get('learning_origin')
  if origin:result['learning_origin']=dict(kind=origin['kind'],source_train_steps=origin['source_train_steps'],source_checkpoint_sha256=origin['checkpoint_sha256'])
 audit=directory/'parallel_audit.json'
 if audit.exists():
  a=json.loads(audit.read_text());result['training_full_native_sensor_audit_passed']=bool(a.get('passed') and a.get('sensor_audits_included') and not a.get('partial'))
 if log.exists():
  matches=re.findall(r'PARALLEL_COLLECT steps=(\d+)/(\d+) version=(\d+) choices=(\d+)',log.read_text())
  if matches:result.update(last_logged_collected_steps=int(matches[-1][0]),last_logged_pose_selections=int(matches[-1][3]))
if 'exception' in r:result['exception']=r['exception']
print(json.dumps(result,indent=2,ensure_ascii=False))
