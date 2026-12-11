import json
import numpy as np
import pytest
from racer_rmappo.peer_communication import PeerTrajectoryUpdate,PeerIntentInbox,PeerIntentUnavailable
from racer_rmappo.native_trajectory import certify_trajectory,ObservedMapGeometry,BSplineTrajectory
from test_native_trajectory import line,scene,limits


def inbox():
    return PeerIntentInbox(episode_id='test',frame_id='world',local_id='a',peer_radii_m={'b':limits().radius})


def message(sequence=0,sent=0.,until=20.,x=3.,radius=None):
    return PeerTrajectoryUpdate(line([x,0,5],[x,0,5],4.,drone='b'),sequence,sent,until,limits().radius if radius is None else radius)


def test_json_roundtrip_and_derivatives_reconstructed():
    m=message();p=json.loads(json.dumps(m.to_payload()));p['trajectory']['derivative_bounds']['speed']=999.
    restored=PeerTrajectoryUpdate.from_payload(p)
    assert restored.trajectory.derivative_bounds()['speed']==0
    np.testing.assert_array_equal(restored.trajectory.sample(2.).position,m.trajectory.sample(2.).position)
    p['trajectory']['duration_s']=3.
    with pytest.raises(ValueError):PeerTrajectoryUpdate.from_payload(p)


def test_inbox_keeps_copy_and_returns_copy():
    box=inbox();m=message();assert box.receive(m,now_s=0.)['accepted']
    m.trajectory.positions=np.ones_like(m.trajectory.positions)*99
    got=box.require_intents(now_s=.1,until_s=10.)[0]
    np.testing.assert_allclose(got.trajectory.sample(1.).position,[3,0,5],rtol=0,atol=1e-12)
    got.trajectory.drone_id='changed'
    assert box.require_intents(now_s=.2,until_s=10.)[0].trajectory.drone_id=='b'


def test_missing_peer_does_not_become_empty_safe_peer_list():
    with pytest.raises(PeerIntentUnavailable,match='MISSING'):inbox().require_intents(now_s=0.,until_s=4.)
    single=PeerIntentInbox(episode_id='test',frame_id='world',local_id='a',peer_radii_m={})
    assert single.require_intents(now_s=0.,until_s=4.)==()


def test_older_version_never_replaces_newer_trajectory():
    box=inbox();box.receive(message(sequence=2,x=3.),now_s=.1)
    assert box.receive(message(sequence=1,x=.1),now_s=.2)['reason']=='OUT_OF_ORDER'
    np.testing.assert_allclose(box.require_intents(now_s=.3,until_s=5.)[0].trajectory.sample(1.).position,[3,0,5],rtol=0,atol=1e-12)


def test_duplicate_packets_do_not_refresh_age_or_receipt_time():
    box=inbox();m=message();box.receive(m,now_s=.1)
    assert box.receive(m,now_s=.9)['reason']=='DUPLICATE'
    assert box.require_intents(now_s=.9,until_s=5.)[0].received_time_s==.1
    with pytest.raises(PeerIntentUnavailable,match='STALE_SOURCE'):box.require_intents(now_s=1.01,until_s=5.)


def test_late_delivery_cannot_make_old_source_data_fresh():
    box=inbox();assert box.receive(message(),now_s=2.)['reason']=='STALE_SOURCE'
    with pytest.raises(PeerIntentUnavailable,match='STALE_SOURCE'):box.require_intents(now_s=2.,until_s=5.)


def test_newer_expired_packet_revokes_older_long_validity():
    box=inbox();box.receive(message(until=20.),now_s=0.)
    assert box.receive(message(sequence=1,sent=.1,until=.2),now_s=.3)['reason']=='EXPIRED'
    with pytest.raises(PeerIntentUnavailable,match='EXPIRED'):box.require_intents(now_s=.3,until_s=5.)
    assert box.receive(message(sequence=0),now_s=.4)['reason']=='OUT_OF_ORDER'
    assert box.receive(message(sequence=2,sent=.4),now_s=.4)['accepted']


def test_conflicting_same_sequence_requires_a_new_version():
    box=inbox();box.receive(message(),now_s=0.)
    assert box.receive(message(x=.2),now_s=.1)['reason']=='CONFLICTING_SAME_SEQUENCE'
    with pytest.raises(PeerIntentUnavailable,match='CONFLICTING'):box.require_intents(now_s=.1,until_s=5.)
    box.receive(message(sequence=1,sent=.2),now_s=.2)
    assert len(box.require_intents(now_s=.2,until_s=5.))==1


def test_identity_and_reset_isolate_episodes():
    box=inbox();box.receive(message(),now_s=0.);box.reset('next')
    assert box.receive(message(),now_s=0.)['reason']=='PEER_FRAME_OR_EPISODE_MISMATCH'
    with pytest.raises(PeerIntentUnavailable,match='MISSING'):box.require_intents(now_s=0.,until_s=5.)
    other=message();other.trajectory.drone_id='unknown'
    assert box.receive(other,now_s=.1)['reason']=='UNREGISTERED_PEER'
    with pytest.raises(ValueError):box.reset('next')


def test_known_vehicle_envelope_and_horizon_are_required():
    box=inbox();assert box.receive(message(radius=.1),now_s=0.)['reason']=='UNDERSIZED_PEER_ENVELOPE'
    with pytest.raises(PeerIntentUnavailable):box.require_intents(now_s=0.,until_s=4.)
    box.receive(message(sequence=1,until=4.),now_s=.1)
    with pytest.raises(PeerIntentUnavailable,match='INSUFFICIENT_HORIZON'):box.require_intents(now_s=.2,until_s=4.1)


def test_shared_clock_and_monotonic_source_time():
    box=inbox();assert box.receive(message(sent=.2),now_s=.1)['reason']=='FUTURE_SOURCE_TIME'
    assert box.receive(message(sequence=1,sent=.2),now_s=.2)['accepted']
    assert box.receive(message(sequence=2,sent=.1),now_s=.3)['reason']=='SOURCE_TIME_REGRESSION'
    with pytest.raises(ValueError):box.require_intents(now_s=.1,until_s=5.)
    for bad in (-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):box.require_intents(now_s=bad,until_s=5.)


def test_moving_endpoint_cannot_claim_future_hold():
    t=line([0,0,5],[3,0,5]);q=np.linspace([0,0,5],[3,0,5],14)
    moving=BSplineTrajectory(t.knots,q,t.yaws,0.,drone_id='b',episode_id='test',map_revision=1)
    with pytest.raises(ValueError,match='moving endpoint'):PeerTrajectoryUpdate(moving,0,0.,20.,limits().radius)


@pytest.mark.parametrize('distance,expected',[(1.8,False),(2.,True)])
def test_received_commitment_obeys_one_meter_outer_gap_and_tracking_margin(distance,expected):
    box=inbox();box.receive(message(x=distance),now_s=0.)
    own=line([0,0,5],[0,0,5],4.,drone='a')
    result=certify_trajectory(own,ObservedMapGeometry(scene()),limits(),tracking_margin=.15,
        peers=box.require_intents(now_s=0.,until_s=4.))
    assert result['passed']==expected
    if not expected:assert result['reason']=='PEER_SEPARATION'


def test_missing_one_of_two_peers_does_not_return_partial_clearance_list():
    l=limits();box=PeerIntentInbox(episode_id='test',frame_id='world',local_id='a',peer_radii_m={'b':l.radius,'c':l.radius})
    box.receive(message(),now_s=0.)
    with pytest.raises(PeerIntentUnavailable) as failure:box.require_intents(now_s=0.,until_s=4.)
    assert failure.value.reasons=={'c':'MISSING'}


def test_rejected_future_timestamp_does_not_poison_next_valid_source_time():
    box=inbox();box.receive(message(sequence=0,sent=0.),now_s=0.)
    assert box.receive(message(sequence=1,sent=100.,until=110.),now_s=.1)['reason']=='FUTURE_SOURCE_TIME'
    with pytest.raises(PeerIntentUnavailable,match='FUTURE_SOURCE_TIME'):
        box.require_intents(now_s=.1,until_s=5.)
    assert box.receive(message(sequence=0,sent=0.),now_s=.2)['reason']=='OUT_OF_ORDER'
    assert box.receive(message(sequence=2,sent=.3),now_s=.3)['accepted']
    assert len(box.require_intents(now_s=.3,until_s=5.))==1
