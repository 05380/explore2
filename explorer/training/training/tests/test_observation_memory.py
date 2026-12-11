from dataclasses import replace
import math
import numpy as np
import pytest
from test_exploration_mission import setup
from racer_rmappo.exploration_mapping import FREE, OCCUPIED
from racer_rmappo.active_observation import first_unknown_cells, augment_clearance_views
from racer_rmappo.exploration_mission import rank_candidates
from racer_rmappo.exploration_planning import clearance_mask
from racer_rmappo.observation_memory import ObservationMemory


def test_only_unresolved_predictions_from_similar_view_are_discounted():
    snap, camera, _, batch = setup()
    pose = batch.slots[0]
    cells = first_unknown_cells(snap, pose, camera, stride=64)
    assert len(cells)>2
    original = snap.state.copy()
    memory = ObservationMemory(snap)
    attempt = memory.begin(snap, pose, cells)
    after = replace(snap, revision=2, state=snap.state.copy())
    resolved = sorted(cells)[:2]
    after.state[resolved[0]], after.state[resolved[1]] = FREE, OCCUPIED
    before_finish = after.state.copy()
    outcome = memory.finish(attempt, after, 2., 10)
    assert outcome['resolved_predicted_cells']==2
    assert outcome['unresolved_predicted_cells']==len(cells)-2
    weights = memory.weights(after, pose, cells)
    assert weights[resolved[0]]==weights[resolved[1]]==1.
    assert set(weights[c] for c in cells-set(resolved))=={.25}
    assert memory.weights(after, pose, {(19,0,0)})=={(19,0,0):1.}
    assert set(memory.weights(after, replace(pose,yaw_rad=math.pi),cells).values())=={1.}
    assert set(memory.weights(after, replace(pose,position_m=(-4.,0.,2.5)),cells).values())=={1.}
    nearby = memory.weights(after, replace(pose,position_m=(.5,0.,2.5)),cells)
    assert all(.25<nearby[c]<1 for c in cells-set(resolved))
    np.testing.assert_array_equal(snap.state,original)
    np.testing.assert_array_equal(after.state,before_finish)


def test_identity_and_fresh_frame_required_and_attempt_cannot_be_reused():
    snap, camera, _, batch = setup()
    pose = batch.slots[0]; cells = first_unknown_cells(snap,pose,camera)
    memory = ObservationMemory(snap); attempt = memory.begin(snap,pose,cells)
    with pytest.raises(ValueError,match='fresh frame'):
        memory.finish(attempt,snap,1.,0)
    after = replace(snap,revision=2)
    memory.finish(attempt,after,1.,0)
    with pytest.raises(ValueError,match='unused'):
        memory.finish(attempt,after,1.,0)
    with pytest.raises(ValueError,match='identity'):
        memory.weights(replace(after,episode_id='reset'),pose,cells)
    with pytest.raises(ValueError,match='stale'):
        memory.weights(snap,pose,cells)
    with pytest.raises(ValueError,match='unknown cells'):
        memory.begin(after,pose,{(0,0,0)})
    fresh = ObservationMemory(replace(after,episode_id='reset'))
    assert set(fresh.weights(replace(after,episode_id='reset'),pose,cells).values())=={1.}


def test_yaw_wrap_and_minimum_weight_preserve_future_reconsideration():
    snap,camera,_,batch=setup();pose=replace(batch.slots[0],yaw_rad=math.pi)
    cell=(16,10,5); memory=ObservationMemory(snap)
    for n in range(8):
        attempt=memory.begin(snap,pose,{cell})
        snap=replace(snap,revision=snap.revision+1)
        memory.finish(attempt,snap,float(n),0)
    assert memory.weights(snap,replace(pose,yaw_rad=-math.pi),{cell})[cell]==.05
    for cfg in ({'position_sigma_m':0},{'repeat_discount':1},{'minimum_weight':float('nan')}):
        with pytest.raises(ValueError,match='parameters'):
            ObservationMemory(snap,**cfg)


def test_memory_changes_utility_without_changing_frozen_slots_or_gateway_access():
    snap,camera,limits,batch=setup()
    repeated=batch.slots[0]
    fresh=replace(repeated,candidate_id='fresh',position_m=(0.,-3.,2.5),path_length_m=8.)
    gateway=replace(batch.slots[1],candidate_id='gateway',source='route_node')
    batch=replace(batch,slots=(repeated,fresh,gateway)+(None,)*29)
    mask=batch.action_mask
    memory=ObservationMemory(snap)
    attempt=memory.begin(snap,repeated,first_unknown_cells(snap,repeated,camera,stride=64))
    snap=replace(snap,revision=2);batch=replace(batch,map_revision=2)
    memory.finish(attempt,snap,2.,0)
    args=(snap,batch,(-1,0,2.5),0,camera,[],3,limits)
    raw=rank_candidates(*args,utility_mode='gain')
    adjusted=rank_candidates(*args,utility_mode='gain',view_memory=memory)
    assert raw[0]['index']==0 and adjusted[0]['index']==1
    assert set(e['index'] for e in raw)==set(e['index'] for e in adjusted)
    assert batch.action_mask==mask
    assert all(batch.resolve(e['index'],batch.batch_id).candidate_id==e['candidate_id'] for e in adjusted)
    assert next(e for e in adjusted if e['candidate_id']=='gateway')['score']>=1


def test_recovery_candidate_support_also_uses_outcomes():
    snap,camera,_,batch=setup(); batch=replace(batch,slots=batch.slots+(None,)*29)
    safe=clearance_mask(snap,.5)
    before,_,_=augment_clearance_views(snap,batch,(0,0,2.5),camera,safe,.5,[],0.)
    pose=next(p for p in before.slots if p and p.source=='clearance_view')
    memory=ObservationMemory(snap)
    attempt=memory.begin(snap,pose,first_unknown_cells(snap,pose,camera))
    snap=replace(snap,revision=2);batch=replace(batch,map_revision=2)
    memory.finish(attempt,snap,1.,0)
    after,features,_=augment_clearance_views(snap,batch,(0,0,2.5),camera,safe,.5,[],2.,view_memory=memory)
    assert any(f['clearance_support_score']<f['raw_clearance_support_score'] for f in features.values())
    assert after.action_mask[-2:]==batch.action_mask[-2:]
    assert all(safe[snap.spec.index(p.position_m)] for p in after.slots if p and p.source=='clearance_view')
