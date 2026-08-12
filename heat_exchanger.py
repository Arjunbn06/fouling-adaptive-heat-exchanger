"""
heat_exchanger.py
------------------
Core sizing and rating equations for a shell-and-tube quench exchanger
downstream of an ethylene cracker furnace (transfer-line-exchanger-style duty:
rapidly cool cracked gas before it reaches downstream separation).

All correlations are standard textbook chemical engineering methods:
  - LMTD method (Kern, "Process Heat Transfer", 1950)
  - Overall heat transfer coefficient with fouling resistance
  - Effectiveness-NTU used to back-solve required flow turndown as U degrades

This module intentionally uses realistic but illustrative fixed design
parameters (geometry, film coefficients) representative of a cracked-gas
quench exchanger. Swap in vendor/plant data sheet values for a real unit.
"""

import numpy as np

# ---------------------------------------------------------------
# Fixed exchanger design parameters (illustrative, representative
# of a cracked-gas quench interchanger)
# ---------------------------------------------------------------
A_DESIGN = 355.0        # m^2, heat transfer area (shell-and-tube, fixed geometry).
                         # Sized with a realistic ~5-10% clean-condition margin above
                         # the duty strictly needed to hit the outlet-temp spec at
                         # design flow -- this is standard practice (a small fouling
                         # allowance is built in), which is why fouling doesn't bite
                         # instantly but does bite meaningfully within a normal
                         # multi-month run length.
H_HOT = 850.0           # W/m^2K, hot-side (cracked gas) film coefficient
H_COLD = 1400.0         # W/m^2K, cold-side (quench oil) film coefficient
R_WALL = 0.00005        # m^2K/W, tube wall resistance (carbon steel, thin wall)

T_HOT_IN = 820.0        # degC, cracked gas inlet (post-furnace)
T_HOT_OUT_SPEC = 350.0  # degC, required outlet temp (quality spec for downstream compression)
T_COLD_IN = 40.0        # degC, quench oil inlet temp

CP_HOT = 2.85           # kJ/kg-K, cracked gas mixture specific heat (approx, ethylene-rich)
CP_COLD = 2.2            # kJ/kg-K, quench oil specific heat

M_DESIGN = 42.0          # kg/s, design mass flow of cracked gas (clean-exchanger baseline)
M_COLD = 65.0             # kg/s, quench oil flow (assumed in excess / effectively constant)

# ---------------------------------------------------------------
# Tube-side hydraulic parameters (for pressure drop)
# ---------------------------------------------------------------
N_TUBES = 620            # number of tubes
D_I_CLEAN = 0.0212       # m, clean tube inside diameter (approx 1" 14BWG)
TUBE_LENGTH = 6.1        # m, tube length (20 ft)
N_PASSES = 2             # tube-side passes
RHO_HOT = 12.5           # kg/m^3, cracked gas density at operating T,P (low - hot gas)
MU_HOT = 2.4e-5          # Pa.s, cracked gas viscosity

DP_LIMIT_KPA = 47.0      # kPa, allowable tube-side pressure drop before the
                         # downstream compressor suction constraint binds.
                         # Illustrative: real limit is set by compressor curve
                         # and upstream furnace outlet pressure.

# Deposit thermal conductivity used to convert fouling resistance Rf into a
# physical deposit thickness (coke/tar deposit in cracked-gas service).
K_DEPOSIT = 1.0          # W/mK, illustrative for a coke/tar deposit (literature range ~0.5-1.5)


def clean_U():
    """Overall U with no fouling (design condition), W/m^2K."""
    inv_u = 1 / H_HOT + 1 / H_COLD + R_WALL
    return 1 / inv_u


def fouled_U(Rf):
    """Overall U with fouling resistance Rf (m^2K/W) added."""
    inv_u = 1 / H_HOT + 1 / H_COLD + R_WALL + Rf
    return 1 / inv_u


def lmtd(t_hot_in, t_hot_out, t_cold_in, t_cold_out):
    """Log-mean temperature difference, counter-current configuration."""
    dt1 = t_hot_in - t_cold_out
    dt2 = t_hot_out - t_cold_in
    if abs(dt1 - dt2) < 1e-6:
        return dt1
    return (dt1 - dt2) / np.log(dt1 / dt2)


def cold_outlet_temp(m_hot, t_hot_in, t_hot_out):
    """Energy balance -> cold-side outlet temp given hot-side duty."""
    q = m_hot * CP_HOT * (t_hot_in - t_hot_out)  # kW
    dt_cold = q / (M_COLD * CP_COLD)
    return T_COLD_IN + dt_cold, q


def required_flow_for_spec(U, tol=1e-3, max_iter=200):
    """
    Given a (possibly fouled) overall U, find the maximum hot-side mass
    flow rate that still allows the exchanger to hit T_HOT_OUT_SPEC.

    As U drops (fouling), less duty is available for a given LMTD, so the
    flow rate must be turned down to keep achieving the same outlet-temp
    quality spec. This mirrors real plant practice: operators throttle
    throughput to protect downstream product quality as exchangers foul,
    rather than accepting an off-spec outlet temperature.

    Solved by bisection on mass flow.
    """
    lo, hi = 0.5, M_DESIGN  # kg/s search range
    for _ in range(max_iter):
        m = (lo + hi) / 2
        t_cold_out, q_needed = cold_outlet_temp(m, T_HOT_IN, T_HOT_OUT_SPEC)
        dTlm = lmtd(T_HOT_IN, T_HOT_OUT_SPEC, T_COLD_IN, t_cold_out)
        q_available = U * A_DESIGN * dTlm / 1000.0  # kW

        if q_available >= q_needed:
            lo = m  # exchanger can handle more flow at spec -> push up
        else:
            hi = m  # can't hit spec at this flow -> pull down
        if hi - lo < tol:
            break
    return lo


# ---------------------------------------------------------------
# PRESSURE DROP
# ---------------------------------------------------------------
# Fouling does two things, not one. It adds thermal resistance (handled
# above), but the deposit layer also physically narrows the tube bore,
# which raises velocity and therefore pressure drop. In many real fouling
# services the pressure-drop / compressor-suction constraint binds BEFORE
# the heat-duty constraint does -- so a model that only tracks duty will
# systematically predict cleaning too late.
#
# Deposit thickness is recovered from fouling resistance via the plane-wall
# approximation  Rf = delta / k_deposit  =>  delta = Rf * k_deposit,
# which is standard for thin deposits where delta << tube radius.


def deposit_thickness(Rf, k_deposit=K_DEPOSIT):
    """Convert fouling resistance (m^2K/W) to deposit thickness (m)."""
    return Rf * k_deposit


def fouled_diameter(Rf):
    """Tube inside diameter reduced by deposit on the wall (both sides)."""
    delta = deposit_thickness(Rf)
    d = D_I_CLEAN - 2 * delta
    return max(d, 1e-4)  # guard against non-physical full blockage


def friction_factor(Re):
    """Darcy friction factor. Laminar below 2300, Blasius in turbulent range."""
    if Re < 2300:
        return 64.0 / max(Re, 1e-6)
    return 0.3164 / (Re ** 0.25)   # Blasius, valid ~4e3 < Re < 1e5


def tube_side_dp_kpa(m_hot, Rf):
    """
    Tube-side pressure drop (kPa) via Darcy-Weisbach, including the
    velocity increase caused by deposit-narrowed tubes.
    """
    d_i = fouled_diameter(Rf)
    a_flow = np.pi * (d_i ** 2) / 4 * (N_TUBES / N_PASSES)  # per-pass flow area
    velocity = m_hot / (RHO_HOT * a_flow)
    Re = RHO_HOT * velocity * d_i / MU_HOT
    f = friction_factor(Re)
    l_total = TUBE_LENGTH * N_PASSES
    dp_pa = f * (l_total / d_i) * (RHO_HOT * velocity ** 2) / 2
    return dp_pa / 1000.0


def max_flow_within_dp_limit(Rf, dp_limit=DP_LIMIT_KPA, tol=1e-3, max_iter=200):
    """
    Largest hot-side flow that keeps tube-side dP at or below the limit,
    given current fouling. Bisection on mass flow.
    """
    lo, hi = 0.5, M_DESIGN
    if tube_side_dp_kpa(hi, Rf) <= dp_limit:
        return hi  # dP not binding at design flow
    for _ in range(max_iter):
        m = (lo + hi) / 2
        if tube_side_dp_kpa(m, Rf) <= dp_limit:
            lo = m
        else:
            hi = m
        if hi - lo < tol:
            break
    return lo


def allowable_flow(Rf):
    """
    THE binding-constraint solver.

    The unit can only run at the LOWER of:
      (a) the flow that still hits the outlet-temperature spec (heat duty), and
      (b) the flow that stays within the tube-side pressure drop limit.

    Returns (flow, binding_constraint_name).
    """
    m_duty = required_flow_for_spec(fouled_U(Rf))
    m_dp = max_flow_within_dp_limit(Rf)
    if m_dp < m_duty:
        return m_dp, "pressure_drop"
    return m_duty, "heat_duty"
