"""
ai_model.py
-----------
The AI layer, and an honest description of what it actually is:

TASK: Predictive maintenance early-warning. Given only the first 20 days
of (noisy) fouling-resistance sensor readings from a cleaning campaign,
predict how many days until throughput drops below a critical threshold
(here, 10% below design flow) — i.e. predict the remaining "runway"
before the unit needs cleaning, using only early data.

WHY THIS IS A REAL ML TASK (not a dressed-up formula):
Different cleaning campaigns have different fouling severity (Rf_inf) and
different fouling speed (tau) — these vary with feed composition, run
length since turnaround, etc., and are NOT known in advance. The model
has to infer the trajectory shape from a short, noisy early window and
generalize to the full 180-day horizon it has never seen. That's a
genuine regression/forecasting problem, solved here with a small
RandomForestRegressor trained on many simulated campaigns.

WHAT IT IS NOT: this is not a claim of forecasting accuracy on real plant
data — it's trained and validated entirely on the synthetic fouling model
in fouling.py. Swap in real historical fouling logs to make this a real
deployable predictor.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from fouling import generate_fouling_trajectory, fouling_resistance
from heat_exchanger import fouled_U, required_flow_for_spec, M_DESIGN

THROUGHPUT_LOSS_THRESHOLD = 0.10   # trigger: 10% below design flow
EARLY_WINDOW_DAYS = 20              # days of data available at prediction time
HORIZON_DAYS = 180


def _throughput_trajectory(rf_inf, tau, n_days=HORIZON_DAYS):
    t = np.arange(n_days)
    rf = fouling_resistance(t, rf_inf=rf_inf, tau=tau)
    flows = np.array([required_flow_for_spec(fouled_U(r)) for r in rf])
    return t, flows


def _day_of_critical_loss(rf_inf, tau, n_days=HORIZON_DAYS):
    """First day throughput falls below (1 - threshold) * design flow."""
    t, flows = _throughput_trajectory(rf_inf, tau, n_days)
    critical = M_DESIGN * (1 - THROUGHPUT_LOSS_THRESHOLD)
    below = np.where(flows < critical)[0]
    return int(below[0]) if len(below) else n_days  # n_days = "never within horizon"


def _extract_early_features(rf_series_early):
    """Simple, explainable features from the early noisy Rf window:
    current level, linear-fit slope, and curvature (2nd-order coeff)."""
    x = np.arange(len(rf_series_early))
    level = rf_series_early[-1]
    slope, intercept = np.polyfit(x, rf_series_early, 1)
    # quadratic term as a crude curvature signal
    coeffs2 = np.polyfit(x, rf_series_early, 2)
    curvature = coeffs2[0]
    return [level, slope, curvature]


def build_training_set(n_campaigns=400, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(n_campaigns):
        rf_inf = rng.uniform(0.00035, 0.00090)   # realistic spread of severity
        tau = rng.uniform(20, 80)                 # realistic spread of speed
        # noisy early-window measurement, independent noise draw per campaign
        t_early, rf_early = generate_fouling_trajectory(
            n_days=EARLY_WINDOW_DAYS, noise_std=0.00001, seed=1000 + i
        )
        # overwrite with the campaign-specific true curve + fresh noise
        true_early = fouling_resistance(t_early, rf_inf=rf_inf, tau=tau)
        noisy_early = true_early + rng.normal(0, 0.00001, size=EARLY_WINDOW_DAYS)
        noisy_early = np.clip(noisy_early, 0, None)

        feats = _extract_early_features(noisy_early)
        target_day = _day_of_critical_loss(rf_inf, tau)

        X.append(feats)
        y.append(target_day)
    return np.array(X), np.array(y)


def train_predictor():
    X, y = build_training_set()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=7)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    return model, mae


def predict_days_remaining(model, rf_early_series):
    feats = np.array(_extract_early_features(rf_early_series)).reshape(1, -1)
    pred_day = model.predict(feats)[0]
    days_remaining = max(0, pred_day - len(rf_early_series))
    return pred_day, days_remaining
