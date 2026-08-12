"""
main.py
-------
End-to-end run:
  1. Simulate one real fouling campaign on the quench exchanger (180 days)
  2. Compute the resulting throughput throttling over time (real physics)
  3. Convert throughput loss into real $ margin loss per day
  4. Train the AI early-warning predictor on many simulated campaigns,
     report its held-out MAE
  5. Use the AI model to make an early prediction from just the first
     20 days of this campaign's (noisy) data
  6. Search cleaning intervals to find the economically optimal one
  7. Save plots + a text summary to outputs/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heat_exchanger import fouled_U, required_flow_for_spec, M_DESIGN, clean_U
from fouling import generate_fouling_trajectory, fouling_resistance, RF_INF, TAU
from economics import (
    daily_margin_loss_usd, cumulative_loss_over_cycle, optimal_cleaning_interval,
    ETHYLENE_COST_PER_MT, HDPE_PRICE_PER_MT, MARGIN_PER_MT, CLEANING_COST_USD
)
from ai_model import (
    train_predictor, predict_days_remaining, EARLY_WINDOW_DAYS,
    THROUGHPUT_LOSS_THRESHOLD
)

OUT_DIR = "/mnt/user-data/outputs"
os.makedirs(OUT_DIR, exist_ok=True)

HORIZON = 180

print("=" * 60)
print("1. Simulating fouling campaign (real Kern-Seaton fouling model)")
print("=" * 60)
t, rf = generate_fouling_trajectory(n_days=HORIZON, noise_std=0.00001, seed=7)
U_t = np.array([fouled_U(r) for r in rf])
print(f"Design (clean) U = {clean_U():.1f} W/m2K")
print(f"After {HORIZON} days, fouled U = {U_t[-1]:.1f} W/m2K "
      f"({100*(1-U_t[-1]/clean_U()):.1f}% degradation)")

print()
print("=" * 60)
print("2. Solving required throughput turndown to hold outlet-temp spec")
print("=" * 60)
flows = np.array([required_flow_for_spec(u) for u in U_t])
print(f"Design flow: {M_DESIGN:.1f} kg/s")
print(f"Flow at day {HORIZON}: {flows[-1]:.1f} kg/s "
      f"({100*(1-flows[-1]/M_DESIGN):.1f}% throughput loss)")

print()
print("=" * 60)
print("3. Converting throughput loss to $ margin impact")
print("=" * 60)
daily_losses = np.array([daily_margin_loss_usd(f) for f in flows])
cum_loss_180 = float(np.sum(daily_losses))
print(f"Ethylene feedstock: ${ETHYLENE_COST_PER_MT:.0f}/MT  |  HDPE product: ${HDPE_PRICE_PER_MT:.0f}/MT"
      f"  |  cracking margin: ${MARGIN_PER_MT:.0f}/MT")
print(f"Cumulative margin lost to fouling over {HORIZON} days (no cleaning): ${cum_loss_180:,.0f}")

print()
print("=" * 60)
print("4. Training AI early-warning predictor (RandomForest, synthetic campaigns)")
print("=" * 60)
model, mae = train_predictor()
print(f"Held-out MAE on predicting 'day of critical throughput loss': {mae:.1f} days")

print()
print("=" * 60)
print(f"5. Early prediction using only first {EARLY_WINDOW_DAYS} days of THIS campaign")
print("=" * 60)
early_rf = rf[:EARLY_WINDOW_DAYS]
pred_day, days_remaining = predict_days_remaining(model, early_rf)
# ground truth for comparison
critical_flow = M_DESIGN * (1 - THROUGHPUT_LOSS_THRESHOLD)
below = np.where(flows < critical_flow)[0]
true_day = int(below[0]) if len(below) else HORIZON
print(f"AI predicted critical day: {pred_day:.0f}  |  Actual: {true_day}  |  "
      f"Predicted days remaining from day {EARLY_WINDOW_DAYS}: {days_remaining:.0f}")

print()
print("=" * 60)
print("6. Searching for economically optimal cleaning interval")
print("=" * 60)
candidates = list(range(15, 181, 5))
ranked = optimal_cleaning_interval(flows, candidates, cleaning_cost=CLEANING_COST_USD)
best_N, best_cost, best_loss_per_cycle = ranked[0]
worst_N, worst_cost, _ = ranked[-1]
print(f"Optimal cleaning interval: every {best_N} days  ->  annualized cost ${best_cost:,.0f}")
print(f"Worst tested interval:     every {worst_N} days  ->  annualized cost ${worst_cost:,.0f}")
print(f"Savings vs worst case: ${worst_cost - best_cost:,.0f} / year")

# ---------------- PLOTS ----------------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Fouling-Adaptive Heat Exchanger Optimizer — Cracker Quench Train", fontsize=13, fontweight="bold")

ax = axes[0, 0]
ax.plot(t, U_t, color="#1f6f4a")
ax.set_title("Overall U vs. time (Kern-Seaton fouling)")
ax.set_xlabel("Day"); ax.set_ylabel("U (W/m²K)")

ax = axes[0, 1]
ax.plot(t, flows, color="#c1502e")
ax.axhline(critical_flow, color="gray", linestyle="--", linewidth=1, label="critical threshold")
ax.axvline(true_day, color="gray", linestyle=":", linewidth=1)
ax.set_title("Required throughput turndown to hold outlet-temp spec")
ax.set_xlabel("Day"); ax.set_ylabel("Flow (kg/s)")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(t, np.cumsum(daily_losses), color="#8a4fbf")
ax.set_title("Cumulative $ margin lost to fouling (no cleaning)")
ax.set_xlabel("Day"); ax.set_ylabel("Cumulative $ lost")

ax = axes[1, 1]
Ns = [r[0] for r in ranked]
costs = [r[1] for r in ranked]
order = np.argsort(Ns)
Ns_sorted = np.array(Ns)[order]; costs_sorted = np.array(costs)[order]
ax.plot(Ns_sorted, costs_sorted, color="#2a5b8c", marker="o", markersize=3)
ax.axvline(best_N, color="green", linestyle="--", linewidth=1, label=f"optimal = {best_N}d")
ax.set_title("Annualized cost vs. cleaning interval")
ax.set_xlabel("Cleaning interval (days)"); ax.set_ylabel("Annualized cost ($)")
ax.legend(fontsize=8)

plt.tight_layout()
plot_path = os.path.join(OUT_DIR, "hx_optimizer_results.png")
plt.savefig(plot_path, dpi=140)
print(f"\nSaved plot: {plot_path}")

# ---------------- TEXT SUMMARY ----------------
summary_path = os.path.join(OUT_DIR, "run_summary.txt")
with open(summary_path, "w") as f:
    f.write("Fouling-Adaptive Heat Exchanger Optimizer — Run Summary\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Design U: {clean_U():.1f} W/m2K | Fouled U (day {HORIZON}): {U_t[-1]:.1f} W/m2K\n")
    f.write(f"Design flow: {M_DESIGN:.1f} kg/s | Flow at day {HORIZON}: {flows[-1]:.1f} kg/s "
            f"({100*(1-flows[-1]/M_DESIGN):.1f}% loss)\n\n")
    f.write(f"Pricing basis: ethylene ${ETHYLENE_COST_PER_MT:.0f}/MT, HDPE ${HDPE_PRICE_PER_MT:.0f}/MT, "
            f"cracking margin ${MARGIN_PER_MT:.0f}/MT\n")
    f.write(f"Cumulative margin lost over {HORIZON} days with no cleaning: ${cum_loss_180:,.0f}\n\n")
    f.write(f"AI predictor held-out MAE: {mae:.1f} days\n")
    f.write(f"Early prediction (day {EARLY_WINDOW_DAYS} data) -> predicted critical day {pred_day:.0f} "
            f"vs actual {true_day}\n\n")
    f.write(f"Optimal cleaning interval: every {best_N} days -> ${best_cost:,.0f}/yr\n")
    f.write(f"Worst tested interval: every {worst_N} days -> ${worst_cost:,.0f}/yr\n")
    f.write(f"Savings from optimal scheduling: ${worst_cost - best_cost:,.0f}/yr\n")
print(f"Saved summary: {summary_path}")
