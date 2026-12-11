import hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from run_vector_long_training import validate_pilot,budget_segments,validate_resume_review


def evidence(root,seconds=120,samples=512):
    r=dict(schema='single_kit_candidate_ppo_pilot_v3',passed=True,task_config={'candidate_ppo':{'episode_steps':seconds}},metrics={'samples':samples})
    p=root/'report.json';p.write_text(json.dumps(r));a=dict(passed=True,timeout_successor_tensor_replay=True,report_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (root/'vector_ppo_audit.json').write_text(json.dumps(a))


def test_long_budget_gate_requires_full_episode_and_matching_audit(tmp_path):
    evidence(tmp_path);validate_pilot(tmp_path)
    p=tmp_path/'report.json';r=json.loads(p.read_text());r['metrics']['samples']=999;p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='does not match'):validate_pilot(tmp_path)
    evidence(tmp_path,seconds=16,samples=128)
    with pytest.raises(ValueError,match='prerequisite'):validate_pilot(tmp_path)
    evidence(tmp_path);p=tmp_path/'vector_ppo_audit.json';r=json.loads(p.read_text());r['timeout_successor_tensor_replay']=False;p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='must pass'):validate_pilot(tmp_path)


@pytest.mark.parametrize('requested,initial,target,updates',[
    (61440,0,61440,[4]*20),
    (35000,0,35328,[4]*11+[2]),
    (35000,2304,35328,[4]*10+[3]),
    (35000,34560,35328,[1]),
    (10752,9216,10752,[2]),
])
def test_budget_counts_saved_steps_and_short_final_segment(requested,initial,target,updates):
    assert budget_segments(requested,initial)==(target,updates)
    assert initial+sum(updates)*768==target


@pytest.mark.parametrize('requested,initial',[(0,0),(35000,1),(35000,-768),(35000,35328)])
def test_invalid_or_already_complete_budget(requested,initial):
    with pytest.raises(ValueError):budget_segments(requested,initial)


def test_resume_rejects_stale_or_failed_review(tmp_path):
    checkpoint=tmp_path/'checkpoint.pt';checkpoint.write_bytes(b'saved checkpoint')
    review=tmp_path/'review.json';record=dict(passed=True,saved_train_steps=2304,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    review.write_text(json.dumps(record));validate_resume_review(checkpoint,review,2304)
    with pytest.raises(ValueError):validate_resume_review(checkpoint,None,2304)
    with pytest.raises(ValueError):validate_resume_review(checkpoint,review,1536)
    record['passed']=False;review.write_text(json.dumps(record))
    with pytest.raises(ValueError):validate_resume_review(checkpoint,review,2304)
    record['passed']=True;review.write_text(json.dumps(record));checkpoint.write_bytes(b'different checkpoint')
    with pytest.raises(ValueError):validate_resume_review(checkpoint,review,2304)
