"""Protect evaluation evidence from reset concatenation and wrong scene seeds."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('evaluation_renderer', ROOT/'training/scripts/render_velocity_evaluation.py')
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def test_trajectory_replay_keeps_one_episode_instead_of_joining_resets():
    report = dict(worlds=1, trajectory_samples=[
        dict(time_s=.1, episode_ids=[0], positions=[[[0,0,1]]]),
        dict(time_s=1., episode_ids=[0], positions=[[[1,0,1]]]),
        dict(time_s=1.1, episode_ids=[1], positions=[[[50,50,1]]]),
    ], coverage_diagnostics=dict(samples=[
        dict(time_s=1., episode_ids=[0], whole_map_coverage=[.3]),
        dict(time_s=1.1, episode_ids=[1], whole_map_coverage=[.001]),
    ]))
    rows, samples, times, positions, episode = renderer.recorded_episode(report, 0)
    assert episode == 0
    assert times.tolist() == [.1,1.]
    assert positions.shape == (2,1,3)
    assert samples[-1]['whole_map_coverage'] == [.3]
    assert max(r['positions'][0][0][0] for r in rows) == 1


def test_nonmonotonic_timestamps_are_rejected_instead_of_fabricating_motion():
    report = dict(worlds=1, trajectory_samples=[
        dict(time_s=1., episode_ids=[0], positions=[[[0,0,1]]]),
        dict(time_s=.1, episode_ids=[0], positions=[[[1,0,1]]]),
    ], coverage_diagnostics=dict(samples=[dict(time_s=1.,episode_ids=[0])]))
    with pytest.raises(ValueError, match='times must increase'):
        renderer.recorded_episode(report,0)


@pytest.mark.parametrize('fresh_receipt',[False,True])
def test_scene_uses_report_seed_and_world_offset_from_frozen_generator(tmp_path,fresh_receipt):
    config_path=tmp_path/'source_snapshot/configs/planned_site_preview.yaml'
    config_path.parent.mkdir(parents=True)
    cfg=yaml.safe_load((ROOT/'configs/planned_site_preview.yaml').read_text())
    cfg.update(seed=999,buildings=1,trees=3,walls=1)
    config_path.write_text(yaml.safe_dump(cfg))
    generator=config_path.parent.parent/'training/racer_rmappo/planned_scene_layout.py'
    generator.parent.mkdir(parents=True)
    shutil.copy2(ROOT/'training/racer_rmappo/planned_scene_layout.py',generator)
    train=tmp_path if fresh_receipt else tmp_path/'train'
    train.mkdir(exist_ok=True)
    (train/'run_manifest.json').write_text(json.dumps(
        {'schema':'velocity_periodic_training_v1'} if fresh_receipt else {'layout_config':str(config_path)}))
    report=dict(checkpoint=str(train/'checkpoint.pt'),layout_seed=123)
    objects,meta=renderer.load_geometry(report,tmp_path/'evaluation.json',world=1)
    assert meta['layout_seed'] == 123+1009
    assert meta['checks']['passed']
    assert [o['kind'] for o in objects].count('house')==1
    assert [o['kind'] for o in objects].count('tree')==3
    spec=importlib.util.spec_from_file_location('expected_frozen_layout',generator)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    expected=module.make_irregular_layout(dict(cfg,seed=123+1009))
    assert objects[0]['position_m'][:2] == [expected['buildings'][0]['x'],expected['buildings'][0]['y']]
    assert np.isclose(objects[0]['size_m'][2],expected['buildings'][0]['eaves'])
