import hashlib,json
from pathlib import Path
import pytest
import torch
from retarget_vector_training import completed_boundary
from run_vector_long_training import budget_segments,validate_resume_review


def write(path,value):path.write_text(json.dumps(value))


def fixture(tmp_path):
    active=tmp_path/'active';segment=active/'segment_000';segment.mkdir(parents=True)
    checkpoint=segment/'checkpoint_4.pt'
    torch.save(dict(train_steps=6912,native_vector_state=dict(version='native_vector_learner_v1',contract={})),checkpoint)
    report=dict(passed=True,initial_train_steps=3840,updates=[{}]*4);write(segment/'report.json',report)
    write(segment/'vector_ppo_audit.json',dict(passed=True,total_samples=3072,
        report_sha256=hashlib.sha256((segment/'report.json').read_bytes()).hexdigest()))
    write(segment/'execution.json',dict(exit_code=0,native_shutdown_returned=True))
    state=dict(stage='stopped_at_saved_segment_boundary',active_native_jobs=False,latest_checkpoint=str(checkpoint),
        saved_total_steps=6912,initial_train_steps=3840,independently_audited_steps=3072)
    write(active/'status.json',state);(active/'STOP_AFTER_SEGMENT').write_text('user reduced budget')
    return active,segment,state


def test_budget_retarget_waits_for_full_segment_and_keeps_total_not_additional(tmp_path):
    active,segment,state=fixture(tmp_path)
    state['stage']='training';write(active/'status.json',state)
    assert completed_boundary(active,19968) is None
    state['stage']='auditing';write(active/'status.json',state)
    assert completed_boundary(active,19968) is None
    state['stage']='stopped_at_saved_segment_boundary';write(active/'status.json',state)
    review=completed_boundary(active,19968);path=tmp_path/'review.json';write(path,review)
    validate_resume_review(segment/'checkpoint_4.pt',path,6912)
    assert budget_segments(19968,review['saved_train_steps'])==(19968,[4,4,4,4,1])
    assert 6912+sum([4,4,4,4,1])*768==19968


@pytest.mark.parametrize('bad',['failed','active','missing_stop','stale_audit','unclean_exit','saved_steps','partial_checkpoint','diagnostic','already_at_target'])
def test_retarget_never_restarts_failed_or_unverified_run(tmp_path,bad):
    active,segment,state=fixture(tmp_path);target=19968
    if bad=='failed':state['stage']='failed_requires_review'
    elif bad=='active':state['active_native_jobs']=True
    elif bad=='missing_stop':(active/'STOP_AFTER_SEGMENT').unlink()
    elif bad=='stale_audit':write(segment/'report.json',dict(passed=True,initial_train_steps=0,updates=[{}]*4))
    elif bad=='unclean_exit':write(segment/'execution.json',dict(exit_code=2,native_shutdown_returned=True))
    elif bad=='saved_steps':state['saved_total_steps']=7680
    elif bad=='partial_checkpoint':
        p=segment/'checkpoint_1.pt';p.write_bytes((segment/'checkpoint_4.pt').read_bytes());state['latest_checkpoint']=str(p)
    elif bad=='diagnostic':
        torch.save(dict(train_steps=6912,native_vector_state=dict(version='native_vector_learner_v1',contract={'diagnostic_fault_injection':[4]})),segment/'checkpoint_4.pt')
    else:target=6912
    write(active/'status.json',state)
    with pytest.raises((ValueError,RuntimeError)):completed_boundary(active,target)
