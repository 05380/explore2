import torch

from racer_rmappo.survivor_evaluation import SurvivorState, SurvivorScheduler
from racer_rmappo.gpu_exploration_map import ResponsibilityScheduler
from racer_rmappo.velocity_exploration_reward import rvo_predicted_peer_clearance


def state(agents=3):
    x = torch.zeros(1, agents, 13)
    x[..., 3] = 1.
    x[0, :, 0] = torch.arange(agents)*5.
    x[..., 2] = 1.5
    return x


def test_individual_collision_does_not_kill_peers_and_cannot_be_counted_twice():
    s = SurvivorState(1, 3, device='cpu')
    hit = torch.tensor([[False, True, False]])
    s.elapsed_s[:] = 12.3
    s.record(hit, torch.zeros_like(hit), state())
    assert s.alive.tolist() == [[True, False, True]]
    assert s.newly_failed.sum() == 1 and s.failure_time_s[0, 1] == 12.3
    s.begin_step()
    s.elapsed_s[:] = 14.
    s.record(hit, torch.zeros_like(hit), state())
    assert not s.newly_failed.any() and s.collision_lost.sum() == 1
    assert s.failure_time_s[0, 1] == 12.3
    assert s.alive.any(-1).all()


def test_two_contact_participants_retire_together_and_last_loss_ends_world():
    s = SurvivorState(1, 3, device='cpu')
    hit = torch.tensor([[True, True, False]])
    s.record(hit, torch.zeros_like(hit), state())
    assert s.alive.tolist() == [[False, False, True]]
    s.begin_step()
    s.record(torch.tensor([[False, False, True]]), torch.zeros_like(hit), state())
    assert not s.alive.any()


def test_reset_restores_only_the_reset_world():
    s = SurvivorState(2, 3, device='cpu')
    hit = torch.tensor([[False, True, False], [False, True, False]])
    s.record(hit, torch.zeros_like(hit), state().expand(2, -1, -1))
    s.reset_indices([0])
    assert s.alive[0].all() and not s.alive[1, 1]
    assert not s.collision_lost[0].any() and s.collision_lost[1, 1]


def test_failed_region_is_owned_by_live_nearest_agent_and_later_visited():
    s = SurvivorState(1, 3, device='cpu')
    positions = state()[..., :3]
    centers = torch.tensor([[0., 0.], [5., 0.], [10., 0.]])
    scheduler = SurvivorScheduler(ResponsibilityScheduler(1, 3, .9, centers, device='cpu'), s)
    s.record(torch.tensor([[False, True, False]]), torch.zeros_like(s.alive), state())
    scheduler.update(torch.tensor([[.3, .2, .4]]), positions)
    owner = int(scheduler.region_owner[0, 1])
    assert owner in (0, 2) and s.alive[0, owner]
    coverage = torch.tensor([[.3, .2, .4]])
    coverage[0, owner] = .95
    scheduler.update(coverage, positions)
    assert scheduler.active_region[0, owner] == 1
    assert scheduler.supporting[0, owner]
    assert scheduler.home_region.tolist() == [[0, 1, 2]]  # Do not drop the lost region denominator.


def test_no_failure_preserves_original_region_scheduling():
    centers = torch.tensor([[0., 0.], [5., 0.], [10., 0.]])
    normal = ResponsibilityScheduler(1, 3, .9, centers, device='cpu')
    scheduler = SurvivorScheduler(normal, SurvivorState(1, 3, device='cpu'))
    coverage = torch.tensor([[.95, .2, .4]])
    assert torch.equal(normal.update(coverage, state()[..., :3]), scheduler.update(coverage, state()[..., :3]))


def test_retired_peer_is_excluded_from_rvo_and_lone_survivor_is_finite():
    positions = state()[..., :3]
    velocity = torch.zeros_like(positions)
    command = velocity[..., :2]
    all_live = rvo_predicted_peer_clearance(positions, velocity, command, (.4, .5, .25), horizon_s=5.)
    masked = rvo_predicted_peer_clearance(positions, velocity, command, (.4, .5, .25), horizon_s=5.,
                                         agent_alive=torch.tensor([[True, False, True]]))
    assert masked[0, 0] > all_live[0, 0] + 4.
    lone = rvo_predicted_peer_clearance(positions, velocity, command, (.4, .5, .25), horizon_s=5.,
                                       agent_alive=torch.tensor([[True, False, False]]))
    assert torch.isfinite(lone).all() and lone[0, 0] > 1.e5


def test_disabled_camera_nan_cannot_clear_unknown_space():
    from test_velocity_coverage_diagnostics import make_mapper
    mapper = make_mapper()
    positions = torch.zeros(2, 2, 3)
    positions[..., 2] = 1.
    orientation = torch.zeros(2, 2, 4)
    orientation[..., 0] = 1.
    depth = torch.full((2, 2, 1, 1), float('inf'))
    depth[0] = float('nan')
    gain = mapper.fuse(depth, positions, orientation)
    assert mapper.state[0].eq(-1).all()
    assert gain['team_unique_new_voxels'][0] == 0
    assert gain['team_unique_new_voxels'][1] > 0


def test_failed_teammate_token_is_masked_without_changing_tensor_width():
    from test_velocity_coverage_diagnostics import make_mapper
    from racer_rmappo.velocity_observation import VelocityObservationBuilder
    mapper = make_mapper()
    scheduler = ResponsibilityScheduler(2, 2, region_centers_xy=mapper.region_centers_xy, device='cpu')
    builder = VelocityObservationBuilder(mapper, scheduler, local_shape_zyx=(4, 6, 6))
    builder.agent_alive = torch.tensor([[True, False], [True, True]])
    local = torch.zeros(2, 2, 13);local[..., 3] = 1.;local[..., 2] = 1.
    obs, _, _, metrics = builder.build(local, torch.ones(2, 2, 4, 4, 4),
                                      torch.zeros(2, 2, 4), torch.zeros(2))
    assert obs['neighbors'].shape == (2, 2, 1, 11)
    assert not obs['neighbor_valid'][0].any() and obs['neighbor_valid'][1].all()
    assert metrics['nearest_peer_center_distance_m'][0, 0] > 1.e5


def test_cleanup_reset_never_clears_the_external_survivor_mask():
    from test_large_patch_cleanup import setup
    _, cleanup, *_ = setup()
    cleanup.agent_alive = torch.ones(cleanup.worlds, cleanup.agents, dtype=torch.bool)
    cleanup.reset_indices([0])
    assert cleanup.agent_alive.all()


def test_dead_teammate_leaves_no_ghost_in_local_map_position_channel():
    from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap
    from racer_rmappo.velocity_observation import VelocityObservationBuilder
    from test_velocity_coverage_diagnostics import make_mapper
    mapper = GpuObservedSwarmMap(1, 2, make_mapper().camera, size_m=(8.,8.,2.),
        pixel_stride=1,responsibility_grid=(1,2),responsibility_regions=2,device='cpu')
    scheduler=ResponsibilityScheduler(1,2,region_centers_xy=mapper.region_centers_xy,device='cpu')
    builder=VelocityObservationBuilder(mapper,scheduler,local_shape_zyx=(4,12,12))
    local=torch.zeros(1,2,13);local[...,3]=1.;local[...,2]=1.;local[0,1,0]=2.5
    args=(local,torch.ones(1,2,4,4,4),torch.zeros(1,2,4),torch.zeros(1))
    before=builder.build(*args)[0]['local_map'][0,0,4]
    builder.agent_alive=torch.tensor([[True,False]])
    after=builder.build(*args)[0]['local_map'][0,0,4]
    assert before.sum()>after.sum()
    assert after.sum()>0  # The healthy drone's own marker remains.
