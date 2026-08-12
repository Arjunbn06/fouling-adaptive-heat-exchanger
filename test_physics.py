"""
test_physics.py
---------------
Sanity checks on the physics. These are the tests that catch the kind of
sign/units/logic errors that silently produce plausible-looking but wrong
numbers -- run with: python3 -m pytest test_physics.py -v
"""

import numpy as np
import pytest

from heat_exchanger import (
    clean_U, fouled_U, lmtd, cold_outlet_temp, required_flow_for_spec,
    tube_side_dp_kpa, fouled_diameter, allowable_flow, deposit_thickness,
    D_I_CLEAN, M_DESIGN, CP_HOT, T_HOT_IN, T_HOT_OUT_SPEC
)
from fouling import fouling_resistance, RF_INF
from economics import daily_margin_loss_usd


def test_fouling_reduces_U():
    """Adding fouling resistance must always reduce overall U."""
    assert fouled_U(0.0) == pytest.approx(clean_U())
    assert fouled_U(0.0005) < clean_U()
    assert fouled_U(0.001) < fouled_U(0.0005)


def test_lmtd_equal_deltas():
    """When dT1 == dT2, LMTD must reduce to that common value (no div-by-zero)."""
    # counter-current with equal terminal differences
    val = lmtd(100.0, 60.0, 40.0, 80.0)   # dt1 = 20, dt2 = 20
    assert val == pytest.approx(20.0, rel=1e-6)


def test_lmtd_between_terminal_differences():
    """LMTD must lie between the two terminal temperature differences."""
    dt1 = T_HOT_IN - 400.0
    dt2 = T_HOT_OUT_SPEC - 40.0
    val = lmtd(T_HOT_IN, T_HOT_OUT_SPEC, 40.0, 400.0)
    assert min(dt1, dt2) <= val <= max(dt1, dt2)


def test_energy_balance_closes():
    """Duty from hot-side energy balance must match the q returned."""
    m = 30.0
    t_cold_out, q = cold_outlet_temp(m, T_HOT_IN, T_HOT_OUT_SPEC)
    q_expected = m * CP_HOT * (T_HOT_IN - T_HOT_OUT_SPEC)
    assert q == pytest.approx(q_expected, rel=1e-9)
    assert t_cold_out > 40.0  # cold side must heat up


def test_fouling_monotonic_in_time():
    """Kern-Seaton Rf must increase monotonically and approach the asymptote."""
    days = np.arange(0, 400)
    rf = fouling_resistance(days)
    assert np.all(np.diff(rf) >= -1e-12)     # non-decreasing
    assert rf[0] == pytest.approx(0.0)
    assert rf[-1] < RF_INF                     # never exceeds asymptote
    assert rf[-1] > 0.95 * RF_INF              # but approaches it


def test_deposit_narrows_tube():
    """Fouling must reduce the tube bore, never increase it."""
    assert fouled_diameter(0.0) == pytest.approx(D_I_CLEAN)
    assert fouled_diameter(0.0006) < D_I_CLEAN
    assert deposit_thickness(0.0006) > 0


def test_dp_increases_with_fouling():
    """At fixed flow, pressure drop must rise as the tube fouls."""
    dp_clean = tube_side_dp_kpa(M_DESIGN, 0.0)
    dp_fouled = tube_side_dp_kpa(M_DESIGN, 0.0006)
    assert dp_fouled > dp_clean


def test_dp_increases_with_flow():
    """At fixed fouling, pressure drop must rise with flow."""
    assert tube_side_dp_kpa(40.0, 0.0003) > tube_side_dp_kpa(20.0, 0.0003)


def test_allowable_flow_never_exceeds_design():
    """Throughput can never exceed the design flow, at any fouling level."""
    for rf in [0.0, 0.0002, 0.0004, 0.0006, 0.001]:
        flow, _ = allowable_flow(rf)
        assert flow <= M_DESIGN + 1e-6
        assert flow > 0


def test_allowable_flow_decreases_with_fouling():
    """More fouling must never allow MORE throughput."""
    flows = [allowable_flow(rf)[0] for rf in [0.0, 0.0002, 0.0004, 0.0006]]
    assert all(flows[i] >= flows[i + 1] - 1e-6 for i in range(len(flows) - 1))


def test_binding_constraint_is_the_minimum():
    """allowable_flow must return the LOWER of the two constraints."""
    from heat_exchanger import max_flow_within_dp_limit
    rf = 0.0004
    flow, which = allowable_flow(rf)
    m_duty = required_flow_for_spec(fouled_U(rf))
    m_dp = max_flow_within_dp_limit(rf)
    assert flow == pytest.approx(min(m_duty, m_dp))
    assert which in ("heat_duty", "pressure_drop")


def test_no_loss_at_design_flow():
    """No throughput shortfall means no margin loss."""
    assert daily_margin_loss_usd(M_DESIGN) == pytest.approx(0.0)
    assert daily_margin_loss_usd(M_DESIGN - 5) > 0
