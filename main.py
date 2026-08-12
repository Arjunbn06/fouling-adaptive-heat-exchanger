"""
main.py
-------
End-to-end run:
  1. Simulate a fouling campaign on the quench exchanger (180 days)
  2. Solve the BINDING constraint each day -- heat duty OR tube-side
     pressure drop, whichever throttles throughput first
  3. Convert throughput loss into $ margin loss per day (real spot prices)
  4. Train the early-warning predictor, report held-out MAE
  5. Make an early prediction from only the first 20 days of noisy data
  6. Search cleaning intervals for the annualized-cost optimum
  7. Sensitivity: how the optimum moves with cleaning cost
  8. Save plots + text summary
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heat_exchanger import (
    fouled_U, clean_U, allowable_flow, tube_side_dp_kpa, fouled_diameter,
    M_DESIGN, DP_LIMIT_KPA, D_I_CLEAN
)
from fouling import generate_fouling_trajectory
from economics import (
    daily_margin_loss_usd, optimal_cleaning_interval,
    ETHYLENE_COST_PER_MT, HDPE_PRICE_PER_MT, MARGIN_PER_MT, CLEANING_COST_USD
)
from ai_model import (
    train_predictor, predict_days_remaining, EARLY_WINDOW_DAYS,
    THROUGHPUT_LOSS_THRESHOLD
)

OUT_DIR = "/mnt/user-data/outputs"
os.makedirs(OUT_DIR, exist_ok=True)
HORIZON = 180

print("=" * 66)
print("1. Fouling campaign (Kern-Seaton asymptotic model)")
print("=" * 66)
t, rf = generate_fouling_trajectory(n_days=HORIZON, noise_std=0.00001, seed=7)
U_t = np.array([fouled_U(r) for r in rf])
print(f"Clean U = {clean_U():.1f} W/m2K  ->  day {HORIZON} U = {U_t[-1]:.1f} W/m2K "
      f"({100*(1-U_t[-1]/clean_U()):.1f}% thermal degradation)")
print(f"Clean bore = {D_I_CLEAN*1000:.2f} mm  ->  day {HORIZON} bore = "
      f"{fouled_diameter(rf[-1])*1000:.2f} mm (deposit narrows tube)")

print()
print("=" * 66)
print("2. Binding constraint: heat duty vs. tube-side pressure drop")
print("=" * 66)
results = [allowable_flow(r) for r in rf]
flows = np.array([r[0] for r in results])
binding = [r[1] for r in results]
dps = np.array([tube_side_dp_kpa(f, r) for f, r in zip(flows, rf)])

n_dp = sum(1 for b in binding if b == "pressure_drop")
first_dp = next((i for i, b in enumerate(binding) if b == "pressure_drop"), None)
print(f"dP limit: {DP_LIMIT_KPA:.0f} kPa")
print(f"Pressure drop is the binding constraint on {n_dp}/{HORIZON} days"
      + (f", first binding at day {first_dp}" if first_dp is not None else ""))
print(f"Design flow {M_DESIGN:.1f} kg/s  ->  day {HORIZON} flow {flows[-1]:.1f} kg/s "
      f"({100*(1-flows[-1]/M_DESIGN):.1f}% throughput loss)")
print(">> Key result: dP binds BEFORE heat duty. A duty-only model would")
print("   schedule cleaning too late and overstate available throughput.")

print()
print("=" * 66)
print("3. Throughput loss -> $ margin impact")
print("=" * 66)
daily_losses = np.array([daily_margin_loss_usd(f) for f in flows])
cum_loss = float(np.sum(daily_losses))
print(f"Ethylene ${ETHYLENE_COST_PER_MT:.0f}/MT | HDPE ${HDPE_PRICE_PER_MT:.0f}/MT "
      f"| margin ${MARGIN_PER_MT:.0f}/MT")
print(f"Cumulative margin lost over {HORIZON}d with no cleaning: ${cum_loss:,.0f}")

print()
print("=" * 66)
print("4. Early-warning predictor (RandomForest)")
print("=" * 66)
model, mae = train_predictor()
print(f"Held-out MAE predicting day-of-critical-loss: {mae:.1f} days")
print("NOTE: trained on synthetic campaigns from the fouling model -- this")
print("      measures curve inversion under noise, not real-world accuracy.")

print()
print("=" * 66)
print(f"5. Prediction from first {EARLY_WINDOW_DAYS} days only")
print("=" * 66)
pred_day, days_remaining = predict_days_remaining(model, rf[:EARLY_WINDOW_DAYS])
critical_flow = M_DESIGN * (1 - THROUGHPUT_LOSS_THRESHOLD)
below = np.where(flows < critical_flow)[0]
true_day = int(below[0]) if len(below) else HORIZON
print(f"Predicted critical day {pred_day:.0f} | actual {true_day} | "
      f"runway from day {EARLY_WINDOW_DAYS}: {days_remaining:.0f} days")

print()
print("=" * 66)
print("6. Economically optimal cleaning interval")
print("=" * 66)
candidates = list(range(3, 181, 2))
ranked = optimal_cleaning_interval(flows, candidates, cleaning_cost=CLEANING_COST_USD)
best_N, best_cost, _ = ranked[0]
worst_N, worst_cost, _ = ranked[-1]
print(f"Optimal: clean every {best_N} days -> ${best_cost:,.0f}/yr")
print(f"Worst tested: every {worst_N} days -> ${worst_cost:,.0f}/yr")
print(f"Delta: ${worst_cost-best_cost:,.0f}/yr")

print()
print("=" * 66)
print("7. Sensitivity -- the optimum is assumption-dependent")
print("=" * 66)
clean_costs = [50_000, 100_000, 150_000, 250_000, 400_000, 600_000]
sens_cost = []
for cc in clean_costs:
    r = optimal_cleaning_interval(flows, candidates, cleaning_cost=cc)
    sens_cost.append(r[0][0])
    print(f"  cleaning cost ${cc:>7,} -> optimal interval {r[0][0]:>3d} days")
print("\n>> The 'right' cleaning interval is not a fixed number -- it moves")
print("   with cleaning cost and product margin. Reporting one number")
print("   without this range would be misleading.")

# ------------------------- PLOTS -------------------------
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
fig.suptitle("Fouling-Adaptive Heat Exchanger Optimizer — Cracker Quench Train",
             fontsize=13, fontweight="bold")

ax = axes[0, 0]
ax.plot(t, U_t, color="#1f6f4a")
ax.set_title("Overall U (thermal degradation)")
ax.set_xlabel("Day"); ax.set_ylabel("U (W/m²K)")

ax = axes[0, 1]
ax.plot(t, dps, color="#2a5b8c", label="tube-side ΔP")
ax.axhline(DP_LIMIT_KPA, color="red", ls="--", lw=1, label=f"limit {DP_LIMIT_KPA:.0f} kPa")
ax.set_title("Pressure drop at allowable flow")
ax.set_xlabel("Day"); ax.set_ylabel("ΔP (kPa)"); ax.legend(fontsize=7)

ax = axes[0, 2]
ax.plot(t, flows, color="#c1502e")
dp_mask = np.array([b == "pressure_drop" for b in binding])
ax.fill_between(t, flows.min()*0.98, flows.max()*1.02, where=dp_mask,
                color="#2a5b8c", alpha=0.12, label="ΔP-limited")
ax.axhline(critical_flow, color="gray", ls="--", lw=1, label="critical threshold")
ax.set_title("Allowable throughput (binding constraint)")
ax.set_xlabel("Day"); ax.set_ylabel("Flow (kg/s)"); ax.legend(fontsize=7)

ax = axes[1, 0]
ax.plot(t, np.cumsum(daily_losses), color="#8a4fbf")
ax.set_title("Cumulative $ margin lost (no cleaning)")
ax.set_xlabel("Day"); ax.set_ylabel("Cumulative $")

ax = axes[1, 1]
Ns = np.array([r[0] for r in ranked]); costs = np.array([r[1] for r in ranked])
o = np.argsort(Ns)
ax.plot(Ns[o], costs[o], color="#2a5b8c", marker="o", ms=3)
ax.axvline(best_N, color="green", ls="--", lw=1, label=f"optimal {best_N}d")
ax.set_title("Annualized cost vs. cleaning interval")
ax.set_xlabel("Interval (days)"); ax.set_ylabel("Annualized cost ($)"); ax.legend(fontsize=7)

ax = axes[1, 2]
ax.plot(clean_costs, sens_cost, marker="s", color="#c1502e")
ax.set_xscale("log")
ax.set_title("Sensitivity: optimum vs. cleaning cost")
ax.set_xlabel("Cleaning cost ($, log)"); ax.set_ylabel("Optimal interval (days)")

plt.tight_layout()
plot_path = os.path.join(OUT_DIR, "hx_optimizer_results.png")
plt.savefig(plot_path, dpi=140)
print(f"\nSaved plot: {plot_path}")

summary_path = os.path.join(OUT_DIR, "run_summary.txt")
with open(summary_path, "w") as f:
    f.write("Fouling-Adaptive Heat Exchanger Optimizer - Run Summary\n")
    f.write("=" * 58 + "\n\n")
    f.write(f"Clean U {clean_U():.1f} -> day{HORIZON} U {U_t[-1]:.1f} W/m2K "
            f"({100*(1-U_t[-1]/clean_U()):.1f}% degradation)\n")
    f.write(f"Clean bore {D_I_CLEAN*1000:.2f}mm -> {fouled_diameter(rf[-1])*1000:.2f}mm\n\n")
    f.write(f"BINDING CONSTRAINT: pressure drop binds on {n_dp}/{HORIZON} days")
    f.write(f", first at day {first_dp}\n" if first_dp is not None else "\n")
    f.write(f"Throughput {M_DESIGN:.1f} -> {flows[-1]:.1f} kg/s "
            f"({100*(1-flows[-1]/M_DESIGN):.1f}% loss)\n\n")
    f.write(f"Pricing: ethylene ${ETHYLENE_COST_PER_MT:.0f}/MT, HDPE ${HDPE_PRICE_PER_MT:.0f}/MT, "
            f"margin ${MARGIN_PER_MT:.0f}/MT\n")
    f.write(f"Cumulative loss {HORIZON}d no cleaning: ${cum_loss:,.0f}\n\n")
    f.write(f"Predictor held-out MAE: {mae:.1f} days (synthetic data only)\n")
    f.write(f"Early prediction day {pred_day:.0f} vs actual {true_day}\n\n")
    f.write(f"Optimal cleaning interval: {best_N} days -> ${best_cost:,.0f}/yr\n")
    f.write("Sensitivity (cleaning cost -> optimal interval):\n")
    for cc, si in zip(clean_costs, sens_cost):
        f.write(f"  ${cc:>7,} -> {si} days\n")
print(f"Saved summary: {summary_path}")
