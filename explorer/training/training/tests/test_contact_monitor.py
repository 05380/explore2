from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer_rmappo.contact_monitor import ContactImpulseAccumulator, IsaacContactMonitor


def test_rotor_contact_converts_impulse_to_newtons_without_cancellation():
    monitor = ContactImpulseAccumulator(['base_link', 'rotor_3'], 1 / 120)
    monitor.add_contact('rotor_3', 'wall', [(0.002, 0., 0.), (-0.002, 0., 0.)])
    assert monitor.forces_n()['rotor_3'] == pytest.approx(.48)
    assert monitor.forces_n()['base_link'] == 0.
    monitor.add_contact('wall', 'rotor_3', [(0., .001, 0.)])
    assert monitor.forces_n()['rotor_3'] == pytest.approx(.60)


def test_unrelated_and_empty_contacts_do_not_trigger_and_reset_clears():
    monitor = ContactImpulseAccumulator(['base_link', 'rotor_3'], 1 / 120)
    monitor.add_contact('other', 'wall', [(100., 0., 0.)])
    monitor.add_contact('base_link', 'wall', [])
    assert max(monitor.forces_n().values()) == 0.
    monitor.add_contact('base_link', 'wall', [(1., 0., 0.)])
    monitor.clear()
    assert max(monitor.forces_n().values()) == 0.


def test_callback_failure_cannot_silently_become_collision_free():
    monitor = IsaacContactMonitor.__new__(IsaacContactMonitor)
    ContactImpulseAccumulator.__init__(monitor, ['base_link'], 1 / 120)
    monitor._decode_path = str
    monitor._callback_error = None
    header = SimpleNamespace(actor0='base_link', actor1='wall',
                             contact_data_offset=0, num_contact_data=1)
    monitor._on_contact_report([header], [SimpleNamespace(impulse=(float('nan'), 0., 0.), separation=-.01)])
    monitor.clear()
    with pytest.raises(RuntimeError, match='contact reporting failed'):
        monitor.forces_n()


@pytest.mark.parametrize('dt', [0., -1., float('nan'), float('inf')])
def test_invalid_physics_dt_rejected(dt):
    with pytest.raises(ValueError, match='physics_dt'):
        ContactImpulseAccumulator(['base_link'], dt)


def test_zero_impulse_contacts_use_separation_without_fabricating_force():
    monitor = ContactImpulseAccumulator(['base', 'rotor'], 1 / 120)
    monitor.add_contact('base', 'wall', [(0., 0., 0.)], [.002])
    assert monitor.touching_bodies() == ()  # Positive speculative contact gap.
    monitor.add_contact('base', 'wall', [(0., 0., 0.)], [-.0001])
    assert monitor.touching_bodies() == ('base',)
    assert monitor.forces_n()['base'] == 0.  # Do not manufacture Newtons.
    monitor.clear()
    monitor.add_contact('rotor', 'wall', [(0., 0., 0.)], [0.])
    assert monitor.touching_bodies() == ('rotor',)
    monitor.clear()
    monitor.add_contact('base', 'wall', [], [])  # CONTACT_LOST carries no points.
    monitor.add_contact('other', 'wall', [(1., 0., 0.)], [-1.])
    assert monitor.touching_bodies() == ()


def test_zero_impulse_callback_and_invalid_separation_fail_closed():
    monitor = IsaacContactMonitor.__new__(IsaacContactMonitor)
    ContactImpulseAccumulator.__init__(monitor, ['base'], 1 / 120)
    monitor._decode_path = str
    monitor._callback_error = None
    header = SimpleNamespace(actor0='wall', actor1='base', contact_data_offset=0, num_contact_data=1)
    monitor._on_contact_report([header], [SimpleNamespace(impulse=(0., 0., 0.), separation=-.001)])
    assert monitor.touching_bodies() == ('base',)
    monitor.clear()
    assert monitor.touching_bodies() == ()
    monitor._on_contact_report([header], [SimpleNamespace(impulse=(0., 0., 0.), separation=float('nan'))])
    monitor.clear()
    with pytest.raises(RuntimeError, match='separation'):
        monitor.touching_bodies()
