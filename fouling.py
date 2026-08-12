"""
fouling.py
----------
Asymptotic fouling model (Kern & Seaton, 1959) — the standard textbook
model for how fouling resistance accumulates on a heat transfer surface
over time between cleanings:

    Rf(t) = Rf_inf * (1 - exp(-t / tau))

where:
    Rf_inf : asymptotic (maximum) fouling resistance the surface approaches
    tau    : time constant governing how fast fouling approaches Rf_inf

This is real, textbook physics (deposition rate proportional to a driving
force, removal rate proportional to shear/deposit thickness, giving a
first-order asymptotic approach). The specific Rf_inf and tau values used
here are illustrative, chosen to be representative of a cracked-gas quench
exchanger (which fouls relatively fast due to coke/tar deposition) —
real plant fouling coefficients are proprietary and would replace these.
"""

import numpy as np

RF_INF = 0.00060   # m^2K/W, asymptotic fouling resistance (representative of a
                   # relatively fast-coking cracked-gas quench service)
TAU = 45.0         # days, fouling time constant


def fouling_resistance(t_days, rf_inf=RF_INF, tau=TAU):
    """Rf(t) per Kern-Seaton asymptotic fouling model."""
    return rf_inf * (1 - np.exp(-t_days / tau))


def generate_fouling_trajectory(n_days=180, noise_std=0.00001, seed=None):
    """
    Generate a fouling resistance trajectory over n_days, with small
    measurement/process noise added (real plant sensor data is noisy).
    Used both for the economics simulation and as training data for the
    AI early-warning predictor.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    rf_clean = fouling_resistance(t)
    noise = rng.normal(0, noise_std, size=n_days)
    rf_noisy = np.clip(rf_clean + noise, 0, None)
    return t, rf_noisy
