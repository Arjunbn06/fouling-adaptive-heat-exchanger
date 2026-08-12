# Fouling-Adaptive Heat Exchanger Optimizer

A model of a shell-and-tube quench exchanger downstream of an ethylene
cracker furnace — the kind of unit that rapidly cools cracked gas before
it reaches downstream compression and separation (representative of a
Gulf Coast integrated petrochemical complex). It answers one question:
**as the exchanger fouls over time, when should it be cleaned, and what
does delaying that decision actually cost?**

The project links four layers that are usually treated separately:

| Layer | What it does | What's real vs. illustrative |
|---|---|---|
| **Heat transfer** | Kern's method / LMTD sizing, overall U with fouling resistance | Real correlations, illustrative fixed geometry/film coefficients |
| **Fouling physics** | Kern-Seaton asymptotic fouling model, `Rf(t) = Rf_inf(1 - e^{-t/tau})` | Real textbook model; severity/rate constants are illustrative |
| **Process consequence** | Solves required throughput turndown to hold outlet-temp spec as U degrades | Real effectiveness-style energy balance |
| **AI predictor** | RandomForestRegressor trained on simulated campaigns, predicts days until critical throughput loss from only the first 20 days of noisy data | Genuine regression task; trained/validated on synthetic data only |
| **Economics** | Converts throughput loss to $/day using real market pricing; searches for the annualized-cost-minimizing cleaning interval | Real spot prices (see below); yield/conversion assumptions stated explicitly |

## Why this structure

Most "AI + supply chain + finance" dashboards fake at least one layer —
synthetic demand curves standing in for real data, or a "risk score"
that's just a relabeled weighted average. Here, the fouling physics is
real, the throughput consequence falls directly out of an energy
balance (not assumed), the AI model is solving an actual forecasting
problem (infer trajectory severity from a short noisy early window), and
the dollar figures use real market pricing pulled at build time. Every
number is either physics, real market data, or an explicitly-labeled
simplification — nothing is decorative.

## Pricing sources (pulled at build time, dated)

- Ethylene, spot, Mont Belvieu: **~$400/MT** (Jan 2026, Intratec)
- HDPE, US spot: **~$1,194/MT** (Q2 2026, IMARC)
- Cracking margin used: **$794/MT** (difference of the above — a simplification; real
  margin accounting involves more feedstock/utility costs)

## Stated simplifications (read before quoting numbers anywhere)

- **Exchanger geometry and film coefficients are illustrative**, not a real
  Exxon or vendor data sheet. Representative of the right order of
  magnitude for a cracked-gas quench service, not a specific unit.
- **Fouling severity/rate constants (`Rf_inf`, `tau`) are illustrative.**
  Real plant fouling coefficients are proprietary and vary by feedstock,
  run length, and inhibitor program.
- **Ethylene yield fraction (0.30) and 1:1 ethylene→PE conversion are
  simplifications** used to translate a throughput number into a product
  margin number. Real cracker yield depends on feedstock (ethane vs.
  naphtha) and furnace severity.
- **Cleaning cost ($150k) is an illustrative placeholder** for
  downtime + labor, not a sourced industry figure.
- **The AI model is trained and validated entirely on synthetic
  campaigns** generated from the fouling model above — it has never seen
  real plant sensor data. Its ~21-day MAE describes how well it predicts
  its *own* synthetic simulation, not real-world accuracy.

None of this is hidden in the output — `main.py` prints the pricing
basis and assumptions as part of the run.

## What it outputs

Running `main.py` prints a full walkthrough to console and saves:
- `hx_optimizer_results.png` — 4-panel plot: U degradation, throughput
  turndown, cumulative $ loss, and annualized cost vs. cleaning interval
- `run_summary.txt` — text summary of the same run

## Run it

```bash
pip install -r requirements.txt
python3 main.py
```

## Project structure

```
heat_exchanger.py   # Kern's method / LMTD, fouled U, required-flow solver
fouling.py           # Kern-Seaton asymptotic fouling model + trajectory generator
ai_model.py           # RandomForest early-warning predictor + training set generator
economics.py           # $ conversion + optimal cleaning interval search
main.py                 # orchestrates the full run, produces plots + summary
```

## Honest scope

This is a portfolio/learning project demonstrating that chemical
engineering fundamentals, a real physical degradation model, an honest
small ML task, and real market economics can be connected into one
coherent decision tool. It is **not** a deployable plant tool and makes
no claim to reflect any real Exxon unit's actual design or performance —
see the simplifications list above.
