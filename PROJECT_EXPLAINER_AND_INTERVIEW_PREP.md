# Fouling-Adaptive Heat Exchanger Optimizer — Project Explainer & Interview Prep

This document has two parts: **what the project actually does** (plain-English, for explaining it out loud), and **questions Exxon could ask you about it**, with the answers you should be ready to give.

---

## Part 1: What we built, in plain English

### The one-sentence version
A tool that models how a heat exchanger in an ethylene cracker gets dirtier over time, figures out what actually breaks first because of that, and calculates the cheapest time to clean it.

### The setup
After cracked gas leaves the furnace in an ethylene plant, it's roughly 800°C and has to be cooled fast — that's the job of a quench exchanger. Over weeks and months, coke and tar deposits build up on the inside of the tubes. This is called **fouling**, and it's a real, expensive, universal problem in this kind of service.

Fouling does two things at once, and most simple models only capture one of them:
1. It insulates the tube wall, so **less heat gets transferred** for the same flow (thermal effect).
2. It **physically narrows the tube**, so the same flow moves faster through a smaller opening, raising pressure drop (hydraulic effect).

### What the model does, step by step
1. **Sizes the exchanger** using Kern's method and the LMTD (log-mean temperature difference) method — standard, textbook heat transfer calculations.
2. **Grows fouling over time** using the Kern-Seaton model, a real, published equation describing how fouling resistance approaches a maximum value over time.
3. **Recomputes two constraints every day of a 180-day run**: how much flow the exchanger can handle before it fails to hit its outlet-temperature spec (heat duty constraint), and how much flow it can handle before pressure drop exceeds what the downstream compressor can tolerate (hydraulic constraint). The exchanger can only run at whichever number is *lower* — that's the "binding constraint."
4. **The key finding**: pressure drop becomes the limiting factor by day 10 — 17 times earlier than heat duty would have predicted on its own. A model that only tracked heat duty would keep running the unit at full flow for months longer than it actually can, and would schedule cleaning far too late.
5. **Turns the throughput loss into money** using real ethylene and HDPE market prices (pulled live, not made up).
6. **Finds the cheapest cleaning schedule** by testing dozens of possible cleaning intervals and picking the one that minimizes total annual cost (cleaning costs + lost margin from running dirty). The answer: clean every 17 days, saving roughly $22M/year compared to the worst tested interval.
7. **Adds a small, honestly-scoped ML model** — a RandomForest that looks at just the first 20 days of noisy fouling data and predicts how many days are left before the unit hits its throughput limit.
8. **Checks its own assumptions** — the "17 days" answer isn't presented as gospel; there's a sensitivity analysis showing how that number moves if cleaning costs are different than assumed.
9. **Validates the physics with 12 automated unit tests** — checking things like "fouling can never make the tube wider" and "the energy balance actually balances."

---

## Part 2: Questions Exxon could ask you, and how to answer them

### Engineering fundamentals

**Q: Walk me through how you sized the heat exchanger.**
> I used Kern's method with the LMTD approach — counter-current configuration, computed the log-mean temperature difference from the four terminal temperatures, and solved for overall U from the individual film coefficients on the hot and cold sides plus wall resistance. Duty is U × A × LMTD, and I back-solved for the maximum flow rate that still hits the target outlet temperature.

**Q: Why does pressure drop matter here — isn't heat duty the real constraint?**
> That was my first assumption too, and it was wrong. Fouling deposits on the inside of the tube, which does two things: it adds thermal resistance (hurts duty) AND physically shrinks the flow area (raises velocity and pressure drop). When I modeled both, pressure drop hit the compressor suction limit at day 10 — heat duty didn't become binding until much later. If I'd only modeled duty, I would have told the plant it could keep running at full rate for way longer than it actually could.

**Q: What's the Kern-Seaton model, and why did you use it instead of something simpler?**
> It's a published asymptotic fouling model — fouling resistance grows over time but approaches a maximum value rather than growing forever, which matches how real deposition/removal equilibrium works physically (deposition rate is roughly constant, removal rate scales with shear and deposit thickness, so you get a first-order approach to an asymptote). A linear fouling model would be wrong at both ends — it'd underestimate early fouling and overestimate late fouling.

**Q: How did you convert fouling resistance into a physical deposit thickness for the pressure drop calculation?**
> Plane-wall approximation: Rf = thickness / thermal conductivity of the deposit, so thickness = Rf × k_deposit. That's a standard simplification valid when the deposit is thin relative to the tube radius, which holds here.

**Q: What are the biggest simplifications in your model, and what would you fix first?**
> Three things, ranked: first, I don't model shell-side pressure drop or use rigorous shell-side correlations like Bell-Delaware — I used a fixed film coefficient. Second, fouling here doesn't depend on velocity, but real fouling is shear-dependent, so there's a feedback loop I'm missing — throttling flow to protect against pressure drop would actually change the fouling rate itself. Third, I haven't validated my fouling severity constant against any published TEMA fouling factor table — that's the single highest-value thing I'd do next to make this credible beyond a demo.

### The economics

**Q: Where did your pricing numbers come from?**
> Live market data at build time — ethylene spot price around $400/MT (Intratec, Mont Belvieu, January 2026) and US HDPE spot around $1,194/MT (IMARC, Q2 2026). I explicitly did not fabricate these.

**Q: Is $794/MT margin realistic?**
> No, and I say so directly in the documentation — it's just HDPE price minus ethylene cost, with no utilities, opex, or fixed-cost allocation. Real cracking margins are more complex. I used it as a clean, defensible approximation for the purpose of comparing *relative* cleaning strategies, not as a claim about actual plant profitability.

**Q: Your optimal cleaning interval is 17 days — how confident are you in that number?**
> Not very, as a standalone number — and I built the sensitivity analysis specifically because of that. It moves from 13 to 27 days as I vary cleaning cost from $50K to $600K. The more defensible claim isn't "17 days," it's "cleaning too often is much cheaper than cleaning too rarely," because the annualized-cost curve is steep on the long-interval side and shallow on the short-interval side. That asymmetry is the real insight.

### The AI/ML component (expect this to be the sharpest line of questioning)

**Q: Your model was trained on data generated by your own equation — isn't that circular?**
> Yes, and I want to be upfront about exactly what that means rather than oversell it. It's not predictive maintenance on real plant data — it's parameter inference from a short, noisy observation window. Different cleaning campaigns have different fouling severity and speed that aren't known in advance; the model has to infer those from just 20 days of noisy readings and generalize to a 180-day horizon it hasn't seen. That's a legitimate regression task, but the reported accuracy (~24 day MAE) measures how well it inverts a known curve under noise — not real-world forecasting accuracy. Real deployment would need historical plant fouling logs, and that would be the first thing I'd change.

**Q: Why RandomForest and not something else?**
> Simplicity and interpretability for a three-feature problem — current fouling level, linear slope, and curvature from the early window. It's easy to explain what each feature means physically. I didn't need the capacity of a neural net for a 3-input regression, and RandomForest gave a reasonable held-out error without a lot of tuning.

**Q: What would you need to make this actually deployable?**
> Real historical fouling logs from an actual unit — ideally with logged cleaning dates so I could validate against ground truth instead of synthetic data. I'd also want real film coefficients and geometry from a vendor data sheet instead of illustrative values, and I'd want to check whether the noise characteristics I assumed for sensor readings match real instrumentation.

### General / behavioral

**Q: Why did you build this instead of something more standard?**
> I wanted a project that was unmistakably chemical engineering — not a dashboard with chemical engineering vocabulary sprinkled on top. Heat exchanger fouling is a real, expensive, universal problem in exactly the kind of plant Exxon runs, and it let me combine real unit operations with quantitative methods I'd already been building through a separate finance project, without faking either side.

**Q: What was the hardest part?**
> Getting the exchanger design parameters calibrated so the physics actually produced a meaningful result. My first version had the exchanger so over-designed that fouling never mattered within the simulation window — the pressure-drop constraint never even engaged. I had to go back, check the actual duty numbers by hand, and recalibrate the geometry and fouling severity until the model produced a physically sensible binding constraint. That process is actually a good story in itself — happy to walk through it if asked.

**Q: What would you build next?**
> Validate the fouling severity against a published TEMA factor for cracked-gas service, add shell-side pressure drop properly, and — if I could get real data — retrain the predictor on actual plant logs instead of synthetic campaigns.

---

## The one line to lead with if asked "tell me about a project"

> "I built a model of a cracker quench exchanger that shows pressure drop, not heat transfer, is what actually limits how long you can run before cleaning — which is the opposite of what a simpler model would tell you, and it's backed by real fouling physics and real market pricing, not just a dashboard."

That's it. Let it prompt follow-up questions rather than trying to cover everything.

---

## Part 3: GitHub upload instructions

The repo is already initialized locally with git history (two commits). You just need to create the GitHub repo and push.

### Step 1 — Create the repo on GitHub
1. Go to https://github.com/new
2. Repository name: `fouling-adaptive-heat-exchanger` (or your choice)
3. Keep it **Public** (so it's visible on your resume link)
4. **Do NOT** check "Initialize with README" — you already have one
5. Click **Create repository**

### Step 2 — Push from your machine
Download and extract the project file I'm sending, then in a terminal:

```bash
cd fouling-adaptive-heat-exchanger
git remote add origin https://github.com/Arjunbn06/fouling-adaptive-heat-exchanger.git
git branch -M main
git push -u origin main
```

If it asks for credentials, use a GitHub Personal Access Token (not your password) — GitHub Settings → Developer Settings → Personal Access Tokens → Generate new token (classic), scope: `repo`.

### Step 3 — Verify
Visit `https://github.com/Arjunbn06/fouling-adaptive-heat-exchanger` and confirm the README renders with the tables and results showing.

### Step 4 — Update your resume link
Make sure the GitHub link on your resume points to this repo (or your GitHub profile, where this will be visible).
