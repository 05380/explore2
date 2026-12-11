import copy
import numpy as np
import pytest
from racer_rmappo.exploration_mapping import ObservedVoxelMap,MapSpec,OCCUPIED,FREE
from racer_rmappo.planning_faults import DiagnosticMapOverlay,MovingMapFault,audit_map_fault_brake
from test_native_trajectory import limits


def test_fault_overlay_preserves_real_map_sensor_provenance_and_novelty():
    mapper=ObservedVoxelMap(MapSpec((-5.,-5.,0.),(20,20,12),.5),'fault')
    mapper.add_surveyed_launch_box((-2.5,-2.5,.5),(2.5,2.5,4.5))
    overlay=DiagnosticMapOverlay(mapper,(.25,2.25,2.25))
    before=mapper.snapshot();cell=overlay.cell
    assert overlay.snapshot().state[cell]==FREE
    overlay.activate();after=overlay.snapshot()
    assert after.state[cell]==OCCUPIED and after.revision==before.revision+1
    np.testing.assert_array_equal(mapper.snapshot().state,before.state)
    np.testing.assert_array_equal(after.sensor_seen,before.sensor_seen)
    np.testing.assert_array_equal(after.trusted_launch,before.trusted_launch)
    assert mapper.revision==before.revision and np.count_nonzero(mapper.log_odds)==0
    with pytest.raises(ValueError):after.state[cell]=FREE
    with pytest.raises(ValueError,match='single activation'):overlay.activate()
    mapper.revision+=1
    assert overlay.snapshot().revision==mapper.revision+1 and overlay.snapshot().state[cell]==OCCUPIED
    with pytest.raises(ValueError,match='outside'):DiagnosticMapOverlay(mapper,(50.,0.,0.))


def test_invalidation_audit_rejects_execution_of_old_reference_and_late_reaction():
    mapper=ObservedVoxelMap(MapSpec((-5.,-5.,0.),(20,20,12),.5),'fault')
    overlay=DiagnosticMapOverlay(mapper,(.25,2.25,2.25))
    report=dict(checks={},stop_reason='DIAGNOSTIC_SAFE_STOP',events=[
        dict(event='DIAGNOSTIC_MAP_CHANGE',time_s=1.,speed_mps=.2,trajectory_id='old'),
        dict(event='REFERENCE_INVALIDATED',time_s=1.),
        dict(event='BRAKE_REQUEST',reason='MAP_INVALIDATED',certificate=dict(passed=True)),
        dict(event='SAFE_STOP',time_s=2.)],
        trace=[dict(time_s=1.05,trajectory_id='brake',speed_mps=.05,substeps=[dict(position_m=[0.,.1,2.5])])])
    valid=copy.deepcopy(report);audit_map_fault_brake(valid,overlay,limits(),.05)
    assert valid['passed']
    old=copy.deepcopy(report);old['trace'][0]['trajectory_id']='old'
    audit_map_fault_brake(old,overlay,limits(),.05)
    assert not old['passed'] and not old['checks']['invalid_reference_not_executed']
    late=copy.deepcopy(report);late['events'][1]['time_s']=1.1
    audit_map_fault_brake(late,overlay,limits(),.05)
    assert not late['passed'] and not late['checks']['update_reaction_within_control_step']
