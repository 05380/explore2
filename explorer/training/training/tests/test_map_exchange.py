import copy
import json
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import MapSpec,ObservedVoxelMap,FrameStamp
from racer_rmappo.map_exchange import LocalMapPublisher,SourceMapInbox


def fixture():
    spec=MapSpec((0.,0.,0.),(5,3,2),.5)
    m=ObservedVoxelMap(spec,'e')
    m.sensor_seen[0,0,0]=True;m.log_odds[0,0,0]=-.4
    m._watermarks={'a':(0,1.)};m.revision=1;m.time_s=1.
    publisher=LocalMapPublisher('a',m,(2,2,2))
    inbox=SourceMapInbox(spec,'e',['a','b'],np.zeros(spec.shape,bool),(2,2,2))
    return m,publisher,inbox


def send(box,p,at=2.,source='a'):
    return box.receive(json.loads(json.dumps(p)),sender_id=source,now_s=at)


def test_duplicate_reorder_replacement_and_reward():
    m,p,b=fixture();old=p.packets()[0]
    r=send(b,old);assert r.accepted and r.newly_available_nonprior_voxels==1 and r.exploration_reward==0
    before=b.snapshot();assert send(b,old).reason=='duplicate'
    assert b.revision==before.revision
    m.log_odds[0,0,0]=.85;m.revision=2;m.time_s=2.
    assert send(b,p.packets()[0]).newly_available_nonprior_voxels==0
    assert send(b,old).reason=='stale'
    assert b.snapshot().state[0,0,0]==1


def test_cross_source_dedup_and_conservative_conflict():
    _,p,b=fixture();a=p.packets()[0];send(b,a)
    other=copy.deepcopy(a);other['source_id']='b';other['log_odds'][0]=.85
    r=send(b,other,source='b');assert r.newly_available_nonprior_voxels==0
    assert b.snapshot().state[0,0,0]==1
    other['revision']=2;other['collected_time_s']=2.;other['log_odds'][0]=.1
    send(b,other,source='b');assert b.snapshot().state[0,0,0]==-1
    other['revision']=3;other['collected_time_s']=3.;other['log_odds'][0]=-.4
    send(b,other,3.,source='b');assert b.snapshot().state[0,0,0]==0


def test_prior_not_transmitted_or_counted():
    m,p,b=fixture();m.trusted_launch[:]=True
    assert len(p.packets())==1 and sum(p.packets()[0]['sensor_seen'])==1
    b=SourceMapInbox(m.spec,'e',['a'],m.trusted_launch,(2,2,2))
    assert send(b,p.packets()[0]).newly_available_nonprior_voxels==0
    assert b.snapshot().sensor_seen.sum()==1


def test_missing_packets_stay_unknown_resync_repairs_edge_tiles():
    m,p,b=fixture();m.sensor_seen[4,2,1]=True;m.log_odds[4,2,1]=.85
    packets=p.packets();assert len(packets)==2
    send(b,packets[1]);assert b.snapshot().state[0,0,0]==-1
    send(b,packets[0]);assert b.snapshot().state[0,0,0]==0
    assert b.snapshot().state[4,2,1]==1


@pytest.mark.parametrize('field,value',[
    ('source_id','unknown'),('episode_id','old'),('revision',True),('revision',0),
    ('collected_time_s',3.),('schema','bad'),('tile',[9,0,0]),('shape',[1,1,1]),
    ('tile_shape',[3,2,2]),('sensor_seen',[0]*8),('log_odds',[float('nan')]*8),
    ('log_odds',[4.]*8),('fusion','different')])
def test_bad_payloads_do_not_mutate(field,value):
    _,p,b=fixture();packet=p.packets()[0];send(b,packet);before=b.snapshot()
    bad=copy.deepcopy(packet);bad[field]=value
    with pytest.raises(ValueError):send(b,bad)
    assert b.revision==before.revision and np.array_equal(b.snapshot().state,before.state)


def test_conflicting_version_and_regression_rejected():
    _,p,b=fixture();packet=p.packets()[0];send(b,packet)
    bad=copy.deepcopy(packet);bad['log_odds'][0]=.85
    with pytest.raises(ValueError,match='conflicting'):send(b,bad)
    bad['revision']=2
    with pytest.raises(ValueError,match='regresses'):send(b,bad)
    with pytest.raises(ValueError,match='clock'):send(b,packet,1.)
    with pytest.raises(ValueError,match='source'):send(b,packet,source='b')


def test_map_contract_and_owner_guard():
    m,p,b=fixture();packet=p.packets()[0];packet['spec']['frame_id']='other'
    with pytest.raises(ValueError,match='contract'):send(b,packet)
    m._watermarks['b']=(0,1.)
    with pytest.raises(ValueError,match='peer'):p.packets()


def test_packet_and_snapshot_copies():
    m,p,b=fixture();packet=p.packets()[0];send(b,packet)
    packet['log_odds'][0]=.85;m.log_odds[:]=.85
    assert b.snapshot().state[0,0,0]==0
    with pytest.raises(ValueError):b.snapshot().state[0,0,0]=1


def test_new_version_cannot_forget_seen_cells():
    m,p,b=fixture();m.sensor_seen[0,0,1]=True;m.log_odds[0,0,1]=-.4
    packet=p.packets()[0];send(b,packet)
    packet['revision']=2;packet['collected_time_s']=2.
    packet['sensor_seen'][0]=0;packet['log_odds'][0]=0.
    with pytest.raises(ValueError,match='regresses'):send(b,packet)
    assert b.snapshot().sensor_seen[0,0,0]


def test_received_obstacle_invalidates_prior_free_geometry():
    from racer_rmappo.native_trajectory import ObservedMapGeometry
    spec=MapSpec((-3.,-3.,0.),(12,12,12),.5)
    local=ObservedVoxelMap(spec,'e');prior=np.ones(spec.shape,bool)
    inbox=SourceMapInbox(spec,'e',['b'],prior)
    point=[.25,.25,3.25]
    assert ObservedMapGeometry(inbox.snapshot()).clearance(point,2.)==2.
    local.sensor_seen[6,6,6]=True;local.log_odds[6,6,6]=.85
    local._watermarks={'b':(0,1.)};local.revision=1;local.time_s=1.
    for packet in LocalMapPublisher('b',local).packets():send(inbox,packet,source='b')
    assert ObservedMapGeometry(inbox.snapshot()).clearance(point,2.)==0.
