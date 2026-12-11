"""Training telemetry retains terminal state and distinguishes independent worlds."""
import json

import numpy as np
import pytest
import torch

from racer_rmappo.velocity_training_diagnostics import VelocityTrainingDiagnostics
from test_velocity_coverage_diagnostics import make_mapper


def info():
    zeros = torch.zeros(2, 2)
    vectors = torch.zeros(2, 2, 3)
    return dict(home_coverage=zeros.clone(), episode_ids=torch.tensor([4, 9]),
                episode_steps=torch.tensor([10, 20]), team_unique_new_columns=torch.tensor([1.,2.]),
                team_unique_new_voxels=torch.tensor([3.,4.]),
                rvo_predicted_peer_clearance_m=torch.ones(2,2),
                terminated=torch.tensor([False,True]), truncated=torch.tensor([False,False]),
                collision=torch.tensor([[False,False],[True,False]]),
                out_of_bounds=torch.zeros(2,2,dtype=torch.bool),team_completed=torch.zeros(2,dtype=torch.bool),
                active_region=torch.tensor([[0,1],[0,1]]), supporting=torch.zeros(2,2,dtype=torch.bool),
                position_local=vectors.clone(), velocity_local=vectors.clone(), body_velocity_local_mps=vectors.clone(),
                command_body_velocity_mps=vectors.clone(),command_yaw_rate_rps=zeros.clone(),
                measured_yaw_rate_rps=zeros.clone(),obstacle_clearance_m=torch.ones(2,2),
                nearest_peer_center_distance_m=torch.full((2,2),.7),minimum_depth_m=torch.ones(2,2),
                max_contact_force_n=torch.tensor([[0.,0.],[2.,0.]]))


def test_training_logs_and_maps_retain_terminal_world_before_reset(tmp_path):
    mapper=make_mapper()
    mapper.state[1]=0
    mapper.seen_columns[1]=True
    measurement=info()
    measurement["home_coverage"]=mapper.region_coverage()
    measurement["position_local"][1,:,0]=3.
    original=mapper.state.clone()
    tracker=VelocityTrainingDiagnostics(tmp_path,2,2,10,snapshot_steps=[1])
    tracker(mapper,measurement)
    assert torch.equal(mapper.state,original)
    mapper.reset_indices([1])
    measurement["position_local"].zero_()
    path=tracker.write()
    saved=json.loads(path.read_text())
    event=json.loads((tmp_path/"training_events.jsonl").read_text())
    motion=json.loads((tmp_path/"training_motion.jsonl").read_text())
    assert event["world"]==1 and event["episode_id"]==9
    assert event["reason"]=="collision" and event["peer_contact_proximity"]
    assert not event["obstacle_contact_proximity"]
    assert event["position_local"][0][0]==motion["position_local"][1][0][0]==3.
    assert saved["episode_ends"][0]["final_whole_map_coverage"]==1.
    maps=np.load(saved["map_snapshots"])
    assert maps["step000001_world001_known"].all()


def test_simultaneous_world_endings_keep_correct_episode_and_reason(tmp_path):
    tracker=VelocityTrainingDiagnostics(tmp_path,2,2,10)
    measurement=info()
    measurement["truncated"][0]=True
    tracker(make_mapper(),measurement)
    rows=[json.loads(line) for line in tracker.event_path.read_text().splitlines()]
    assert [(r["world"],r["episode_id"],r["reason"]) for r in rows]==[(0,4,"timeout"),(1,9,"collision")]


def test_existing_telemetry_is_not_overwritten(tmp_path):
    (tmp_path/"training_events.jsonl").write_text("preserved")
    with pytest.raises(ValueError,match="already exists"):
        VelocityTrainingDiagnostics(tmp_path,2,2,10)
