import numpy as np
import pytest
from racer_rmappo.exploration_planning import CandidateBatch,ObservationPose
from racer_rmappo.candidate_policy import CandidateObservation
from racer_rmappo.region_benchmark import select_region_rule,select_region_feedback_rule
from racer_rmappo.execution_feedback import RESULT_FIELDS


def observation():
    poses=tuple(ObservationPose(str(i),(float(i),0.,2.5),0.,1.,'clearance_view',(0,0,0)) for i in range(3))
    batch=CandidateBatch('batch','ep',1,poses+(None,)*61,False)
    tokens=np.zeros((64,32),np.float32);tokens[:3,4]=1;tokens[:3,5]=.25;tokens[:3,13]=1
    tokens[:3,17]=np.array([1.,5.,2.])/64
    return CandidateObservation(batch,0.,dict(candidates=tokens,action_mask=np.asarray(batch.action_mask),present=np.array([p is not None for p in batch.slots])))


def result(o,index,**values):
    for name,value in values.items():o.tensors['candidates'][index,20+RESULT_FIELDS.index(name)]=value


def test_no_history_matches_baseline_and_preserves_inputs():
    o=observation();before={k:v.copy() for k,v in o.tensors.items()}
    assert select_region_feedback_rule(o)[0]==select_region_rule(o)[0]==1
    assert all(np.array_equal(v,before[k]) for k,v in o.tensors.items())


def test_empty_completed_view_loses_to_untried_complementary_view():
    o=observation();result(o,1,has_result=1,observed=1,has_settled_frame=1)
    assert select_region_rule(o)[0]==1
    action,details=select_region_feedback_rule(o)
    assert action==2 and next(r for r in details['ranking'] if r['index']==1)['measured_outcome_factor']==.05


def test_information_or_support_can_preserve_useful_view():
    for values in [dict(actual_new_voxels_over_500=.01),dict(resolved_free_support_fraction=1.),dict(log1p_new_connected_volume_m3=.01)]:
        o=observation();result(o,1,has_result=1,observed=1,**values)
        assert select_region_feedback_rule(o)[0]==1


def test_interrupted_execution_is_not_bad_sensor_evidence():
    o=observation();result(o,1,has_result=1,interrupted=1)
    assert select_region_feedback_rule(o)[0]==1


def test_masks_commit_and_wait_remain_authoritative():
    o=observation();result(o,1,has_result=1,observed=1)
    o.tensors['action_mask'][2]=False
    assert select_region_feedback_rule(o)[0]==0
    o.tensors['action_mask'][64]=True
    assert select_region_feedback_rule(o)[0]==64
    o.tensors['action_mask'][:65]=False
    assert select_region_feedback_rule(o)[0]==65
    o.tensors['action_mask'][65]=False
    with pytest.raises(ValueError):select_region_feedback_rule(o)


def test_legacy_observation_cannot_silently_claim_feedback():
    o=observation();o.tensors['candidates']=o.tensors['candidates'][:,:20]
    with pytest.raises(ValueError):select_region_feedback_rule(o)
