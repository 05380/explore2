import copy
import json
from pathlib import Path
import sys
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from audit_resume_boundary import exact
from queue_vector_continuation import prerequisite_ready,mirror_training_status,mirror_evaluation_status
from run_vector_long_training import estimate_disk_budget,budget_segments
from racer_rmappo.scaling_selection import choose_world_count,validate_scaling_evidence,resize_learner,sha,review_completed_checkpoint
from racer_rmappo.vector_checkpoint import learner_contract,save_vector_checkpoint,restore_vector_checkpoint
from racer_rmappo.candidate_policy import CandidateActorCritic,SCHEMA


def cases():
    base=dict(passed=True,full_episode_successor_audit=True,samples=1536,updates=2,
        sampled_gpu_peak_mib=11520,unused_peer_episode_allowance_s=24,initial_parameter_sha256='same-model')
    return [dict(base,num_envs=4,case='world4_steps192',wall_s=1000.,late_samples_after_60s=700,pose_choice_samples=220),
        dict(base,num_envs=8,case='world8_steps96',wall_s=800.,late_samples_after_60s=600,pose_choice_samples=240)]


def test_child_finishing_between_polls_publishes_final_audit_and_evaluation():
    state=dict(stage='auditing',independently_audited_steps=6144,saved_new_steps=9216,
               evaluation_stage='auditing',evaluation_case='ppo_19968',active_native_jobs=False)
    mirror_training_status(state,dict(stage='training_budget_complete_evaluation_pending',
        saved_total_steps=19968,saved_new_steps=9216,independently_audited_steps=9216,
        latest_checkpoint='final.pt',active_native_jobs=False))
    assert state['independently_audited_steps']==state['saved_new_steps']==9216
    assert state['latest_checkpoint']=='final.pt'
    mirror_evaluation_status(state,dict(stage='evaluation_complete',case='ppo_19968',active_native_jobs=False))
    assert state['evaluation_stage']=='evaluation_complete'
    assert not state['active_native_jobs']


def test_selection_requires_actual_speed_and_useful_later_samples():
    assert choose_world_count(cases())['worlds']==8
    for key,value in [('wall_s',950),('late_samples_after_60s',200),('pose_choice_samples',30),
                      ('unused_peer_episode_allowance_s',1000),('sampled_gpu_peak_mib',None)]:
        rows=cases();rows[1][key]=value
        result=choose_world_count(rows);assert result['worlds']==4 and not all(result['checks'].values())
    rows=cases();rows[1]['passed']=False
    with pytest.raises(ValueError,match='audited'):choose_world_count(rows)


def scaling_fixture(root,parent):
    rows=cases()
    for row in rows:
        directory=root/row['case'];directory.mkdir()
        report=dict(passed=True,num_envs=row['num_envs'],metrics=dict(samples=1536,wall_s=row['wall_s']),
            updates=[{},{}],initial_parameter_sha256='same-model',scaling_benchmark=dict(parent_sha256=sha(parent)))
        (directory/'report.json').write_text(json.dumps(report))
        (directory/'vector_ppo_audit.json').write_text(json.dumps(dict(passed=True,timeout_successor_tensor_replay=True,report_sha256=sha(directory/'report.json'))))
        (directory/'execution.json').write_text(json.dumps(dict(exit_code=0,native_shutdown_returned=True)))
        row.update(report_sha256=sha(directory/'report.json'),parent_sha256=sha(parent))
    (root/'comparison.json').write_text(json.dumps(dict(passed=True,checks=dict(complete=True),cases=rows)))
    (root/'status.json').write_text(json.dumps(dict(stage='comparison_complete',active_native_jobs=False)))


def test_resize_gate_rejects_stale_native_audit_and_changed_parent(tmp_path):
    parent=tmp_path/'parent.pt';parent.write_bytes(b'checkpoint identity')
    scaling_fixture(tmp_path,parent)
    selection,evidence=validate_scaling_evidence(tmp_path,parent)
    assert selection['worlds']==8 and evidence
    parent.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='parent'):validate_scaling_evidence(tmp_path,parent)
    parent.write_bytes(b'checkpoint identity')
    report=tmp_path/'world8_steps96/report.json';report.write_text(report.read_text()+'\n')
    with pytest.raises(ValueError,match='stale'):validate_scaling_evidence(tmp_path,parent)


def learner_fixture(root):
    settings=dict(learning_rate=.0003,total_steps=1536,rollout_steps=768,minibatch_size=128)
    contract=learner_contract({'depth_m':10},dict(candidate_ppo=settings),{'clearance_m':1},4)
    model=CandidateActorCritic();optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    optimizer.zero_grad();sum(p.square().sum() for p in model.parameters()).backward();optimizer.step()
    checkpoint=root/'checkpoint_1.pt'
    save_vector_checkpoint(checkpoint,model,optimizer,settings,10752,None,{},contract)
    report=root/'report.json';report.write_text(json.dumps(dict(passed=True,updates=[{}],initial_train_steps=9216)))
    (root/'vector_ppo_audit.json').write_text(json.dumps(dict(passed=True,total_samples=1536,report_sha256=sha(report))))
    (root/'execution.json').write_text(json.dumps(dict(exit_code=0,native_shutdown_returned=True)))
    return checkpoint,contract


def test_explicit_world_resize_preserves_learning_state_and_counter(tmp_path):
    parent,contract=learner_fixture(tmp_path)
    before=torch.load(parent,weights_only=True)
    assert review_completed_checkpoint(parent)['saved_train_steps']==10752
    evidence_file=tmp_path/'checked.json';evidence_file.write_text('{}')
    selection=choose_world_count(cases());path=tmp_path/'resize.pt'
    resize_learner(parent,8,path,selection,{str(evidence_file):sha(evidence_file)})
    after=torch.load(path,weights_only=True)
    for key in ('model','optimizer','train_steps','training_config'):assert exact(before[key],after[key])
    assert exact(before['native_vector_state']['rng'],after['native_vector_state']['rng'])
    assert after['parallel_resize']['source_sha256']==sha(parent)
    changed=copy.deepcopy(contract);changed['num_envs']=8
    restored,adam,metadata=restore_vector_checkpoint(path,changed,SCHEMA)
    assert exact(restored.state_dict(),before['model']) and exact(adam.state_dict(),before['optimizer'])
    assert metadata['train_steps']==10752
    with pytest.raises(ValueError,match='contract differs'):restore_vector_checkpoint(path,contract,SCHEMA)
    evidence_file.write_text('{"modified":true}')
    with pytest.raises(ValueError,match='evidence changed'):
        resize_learner(parent,8,tmp_path/'another.pt',selection,{str(evidence_file):'old-hash'})


def test_benchmark_checkpoint_is_not_promoted_to_training(tmp_path):
    parent,_=learner_fixture(tmp_path);saved=torch.load(parent,weights_only=True)
    saved['native_vector_state']['contract']['scaling_benchmark']='world_count_v1';torch.save(saved,parent)
    with pytest.raises(ValueError,match='production'):review_completed_checkpoint(parent)
    proof=tmp_path/'checked.json';proof.write_text('{}')
    with pytest.raises(ValueError,match='production'):
        resize_learner(parent,8,tmp_path/'resized.pt',choose_world_count(cases()),{str(proof):sha(proof)})


def test_queue_never_starts_after_failed_or_incomplete_scaling():
    for stage in ('native_benchmark','auditing','prepared'):
        assert not prerequisite_ready(dict(stage=stage,active_native_jobs=False))
    for stage in ('review_required','stopped_at_case_boundary'):
        with pytest.raises(RuntimeError):prerequisite_ready(dict(stage=stage,active_native_jobs=False))
    assert not prerequisite_ready(dict(stage='comparison_complete',active_native_jobs=True))
    assert prerequisite_ready(dict(stage='comparison_complete',active_native_jobs=False))


def test_storage_budget_uses_new_samples_and_keeps_reserve(tmp_path):
    (tmp_path/'report.json').write_text(json.dumps(dict(metrics=dict(samples=1536))))
    budget=estimate_disk_budget(tmp_path,9216)
    assert budget['required_free_bytes']==int(33.5*1024**3)
    assert budget['reserve_bytes']==15*1024**3
    larger=estimate_disk_budget(tmp_path,18432)
    assert larger['required_free_bytes']-budget['required_free_bytes']==18*1024**3
    assert budget_segments(19968,10752)==(19968,[4,4,4])
    with pytest.raises(ValueError):estimate_disk_budget(tmp_path,0)
