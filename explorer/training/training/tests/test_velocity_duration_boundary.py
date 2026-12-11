import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_velocity_duration_probe_at_boundary.py'
spec = importlib.util.spec_from_file_location('duration_boundary', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_diagnostic_releases_only_its_own_stop_marker(tmp_path):
    marker = tmp_path / 'STOP_AFTER_SEGMENT'
    marker.write_text(json.dumps(dict(owner='probe')))
    assert module.owns_marker(marker, 'probe')
    with pytest.raises(RuntimeError, match='operator'):
        module.release_marker(marker, 'different_probe')
    assert marker.exists()
    module.release_marker(marker, 'probe')
    assert not marker.exists()


def test_operator_empty_stop_marker_is_never_removed(tmp_path):
    marker = tmp_path / 'STOP_AFTER_SEGMENT'
    marker.touch()
    assert not module.owns_marker(marker, 'probe')
    with pytest.raises(RuntimeError):
        module.release_marker(marker, 'probe')
    assert marker.exists()
