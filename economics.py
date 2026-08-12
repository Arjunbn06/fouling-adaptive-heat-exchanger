"""
economics.py
------------
Converts exchanger fouling -> throughput loss -> real dollar impact, and
finds the cleaning interval that minimizes total annualized cost
(cleaning cost + margin lost to fouling-throttled throughput).

Pricing basis (pulled from live market data, see README for sources/dates):
    Ethylene (feedstock, spot, Mont Belvieu): ~$400 / metric ton  (Jan 2026, Intratec)
    HDPE (US spot):                            ~$1,194 / metric ton (Q2 2026, IMARC)

SIMPLIFICATION (stated explicitly, not hidden): converting cracked-gas
throughput loss into lost PE production uses an illustrative ethylene
yield fraction typical of steam cracking (~0.30 on a cracked-gas mass
basis) and assumes 1:1 ethylene->PE mass conversion. Real yield depends
on feedstock (ethane vs naphtha) and furnace severity — replace with
actual plant yield data for a real analysis.
"""

import numpy as np

ETHYLENE_COST_PER_MT = 400.0     # $/MT, feedstock
HDPE_PRICE_PER_MT = 1194.0       # $/MT, product
ETHYLENE_YIELD_FRACTION = 0.30   # illustrative, cracked-gas -> ethylene mass yield
MARGIN_PER_MT = HDPE_PRICE_PER_MT - ETHYLENE_COST_PER_MT  # $794/MT cracking margin, illustrative

CLEANING_COST_USD = 150_000.0    # illustrative: downtime + labor for an exchanger clean
SECONDS_PER_DAY = 86400.0


def daily_margin_loss_usd(m_actual_kg_s, m_design_kg_s=42.0):
    """
    $ / day lost due to throughput throttled below design flow.
    """
    lost_flow_kg_s = max(0.0, m_design_kg_s - m_actual_kg_s)
    lost_kg_per_day = lost_flow_kg_s * SECONDS_PER_DAY
    lost_mt_per_day = lost_kg_per_day / 1000.0
    lost_ethylene_mt = lost_mt_per_day * ETHYLENE_YIELD_FRACTION
    return lost_ethylene_mt * MARGIN_PER_MT


def cumulative_loss_over_cycle(flows, cycle_len_days, m_design_kg_s=42.0):
    """Sum of daily margin loss over one cleaning cycle of given length."""
    flows_cycle = flows[:cycle_len_days]
    losses = [daily_margin_loss_usd(f, m_design_kg_s) for f in flows_cycle]
    return float(np.sum(losses))


def optimal_cleaning_interval(flows, candidate_days, m_design_kg_s=42.0,
                               cleaning_cost=CLEANING_COST_USD, horizon_days=365):
    """
    For each candidate cleaning interval N (days), compute the annualized
    total cost = (horizon/N) cleanings * cleaning_cost + cumulative fouling
    margin loss per cycle * (horizon/N) cycles.
    Returns the interval minimizing annualized total cost.
    """
    results = []
    for N in candidate_days:
        N = min(N, len(flows))
        loss_per_cycle = cumulative_loss_over_cycle(flows, N, m_design_kg_s)
        cycles_per_year = horizon_days / N
        annual_cost = cycles_per_year * (cleaning_cost + loss_per_cycle)
        results.append((N, annual_cost, loss_per_cycle))
    results.sort(key=lambda r: r[1])
    return results  # sorted best -> worst
