import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('epoch_report',Path(__file__).parents[1]/'scripts/summarize_epoch_pilot.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


@pytest.mark.parametrize('episode,expected',[
    ({'successful':True,'terminated':True},'success'),
    ({'terminated':True},'failure'),
    ({'truncated':True},'horizon'),
    ({'truncated':True,'truncation_reason':'PEER_EPISODE_RESET_BARRIER'},'peer_truncated'),
    ({'truncated':True,'truncation_reason':'PEER_CONTROL_BARRIER'},'peer_truncated'),
    ({'end_time_s':91.,'collector_budget_ended':True},'budget_partial'),
])
def test_episode_ends_do_not_hide_censoring(episode,expected):
    assert report.episode_kind(episode)==expected


@pytest.mark.parametrize('episode',[
    {'successful':True}, {'successful':True,'terminated':True,'truncated':True},
    {'truncated':True,'truncation_reason':'unexpected'},
])
def test_ambiguous_records_are_rejected(episode):
    with pytest.raises(ValueError):report.episode_kind(episode)
