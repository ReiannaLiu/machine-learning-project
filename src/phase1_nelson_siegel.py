# =============================================================================
# phase1_nelson_siegel.py
#
# Replicates the BENCHMARK models from Table 1 of Richman & Scognamiglio (2024):
#   - NS  AR  : Nelson-Siegel  with independent AR(1) for each beta factor
#   - NS  VAR : Nelson-Siegel  with joint VAR(1) for all beta factors
#   - NSS AR  : Nelson-Siegel-Svensson with AR(1)
#   - NSS VAR : Nelson-Siegel-Svensson with VAR(1)
#
# For each model we produce:
#   - Point forecasts  (1-step-ahead)
#   - 95% prediction intervals
#   - Metrics: MSE, MAE, PICP, MPIW  (same as paper Table 1)
#
#
# INSTALL:
#   pip install pandas numpy scipy statsmodels matplotlib
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.api import VAR
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
PANEL_CSV  = Path("data/processed/eiopa_panel.csv")
OUTPUT_DIR = Path("results/phase1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END  = pd.Timestamp("2024-12-31")   # last training date
TEST_START = pd.Timestamp("2025-01-31")   # first test date
ALPHA      = 0.95                          # prediction interval coverage

# ---------------------------------------------------------------------------
# STEP 1 — Load data
# ---------------------------------------------------------------------------
print("Loading panel data ...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel.sort_values(["date", "country", "maturity"]).reset_index(drop=True)

dates     = sorted(panel["date"].unique())
countries = sorted(panel["country"].unique())
maturities = list(range(1, 151))

print(f"  {len(dates)} months  |  {len(countries)} countries  |  maturities 1-150")
print(f"  Train: {dates[0].date()} to {TRAIN_END.date()}")
print(f"  Test : {TEST_START.date()} to {dates[-1].date()}\n")

# Pivot to wide: index=date, columns=maturity, for each country
# We'll work country-by-country
def get_country_matrix(country):
    """Return DataFrame: rows=dates, columns=maturities 1..150"""
    df = (
        panel[panel["country"] == country]
        .pivot(index="date", columns="maturity", values="yield")
        .sort_index()
    )
    df = df.reindex(columns=maturities)
    return df


# ---------------------------------------------------------------------------
# STEP 2 — Nelson-Siegel factor loadings
# ---------------------------------------------------------------------------
def ns_loadings(tau, lam):
    """
    Returns (L, S, C) factor loadings for maturity tau and decay lambda.
    tau : array of maturities
    lam : scalar decay parameter
    """
    tau  = np.asarray(tau, dtype=float)
    exp  = np.exp(-lam * tau)
    L    = np.ones_like(tau)                      # level
    S    = (1 - exp) / (lam * tau)               # slope
    C    = S - exp                                # curvature
    return L, S, C

def nss_loadings(tau, lam1, lam2):
    """
    Returns (L, S, C1, C2) factor loadings for Nelson-Siegel-Svensson.
    """
    tau  = np.asarray(tau, dtype=float)
    e1   = np.exp(-lam1 * tau)
    e2   = np.exp(-lam2 * tau)
    L    = np.ones_like(tau)
    S    = (1 - e1) / (lam1 * tau)
    C1   = S - e1
    C2   = (1 - e2) / (lam2 * tau) - e2
    return L, S, C1, C2


# ---------------------------------------------------------------------------
# STEP 3 — Fit NS/NSS to a single yield curve (one date, one country)
# ---------------------------------------------------------------------------
def fit_ns(yields, tau, lam):
    """
    Given observed yields and fixed lambda, solve OLS for beta0, beta1, beta2.
    Returns (betas, fitted, residuals)
    """
    L, S, C = ns_loadings(tau, lam)
    X = np.column_stack([L, S, C])
    y = np.asarray(yields)
    mask = ~np.isnan(y)
    if mask.sum() < 4:
        return np.array([np.nan, np.nan, np.nan]), np.full_like(y, np.nan), np.full_like(y, np.nan)
    betas, _, _, _ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    fitted = X @ betas
    return betas, fitted, y - fitted

def fit_nss(yields, tau, lam1, lam2):
    """OLS fit for NSS model with fixed lambda1, lambda2."""
    L, S, C1, C2 = nss_loadings(tau, lam1, lam2)
    X = np.column_stack([L, S, C1, C2])
    y = np.asarray(yields)
    mask = ~np.isnan(y)
    if mask.sum() < 5:
        return np.array([np.nan]*4), np.full_like(y, np.nan), np.full_like(y, np.nan)
    betas, _, _, _ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    fitted = X @ betas
    return betas, fitted, y - fitted


# ---------------------------------------------------------------------------
# STEP 4 — Estimate lambda by minimizing in-sample fit over training data
# ---------------------------------------------------------------------------
def estimate_lambda_ns(country_matrix, tau):
    """Find lambda that minimizes average SSR over all training dates."""
    train = country_matrix[country_matrix.index <= TRAIN_END]
    def objective(lam):
        total_sse = 0.0
        for _, row in train.iterrows():
            y = row.values
            mask = ~np.isnan(y)
            if mask.sum() < 4:
                continue
            _, fitted, resid = fit_ns(y, tau, lam[0])
            total_sse += np.nansum(resid**2)
        return total_sse
    result = minimize(objective, x0=[0.0609], bounds=[(0.01, 1.0)], method="L-BFGS-B")
    return result.x[0]

def estimate_lambda_nss(country_matrix, tau):
    """Find lam1, lam2 that minimize average SSR for NSS."""
    train = country_matrix[country_matrix.index <= TRAIN_END]
    def objective(lams):
        lam1, lam2 = lams
        if lam1 <= 0 or lam2 <= 0 or abs(lam1 - lam2) < 1e-4:
            return 1e10
        total_sse = 0.0
        for _, row in train.iterrows():
            y = row.values
            mask = ~np.isnan(y)
            if mask.sum() < 5:
                continue
            _, fitted, resid = fit_nss(y, tau, lam1, lam2)
            total_sse += np.nansum(resid**2)
        return total_sse
    result = minimize(objective, x0=[0.0609, 0.03],
                      bounds=[(0.01, 1.0), (0.01, 1.0)], method="L-BFGS-B")
    return result.x[0], result.x[1]


# ---------------------------------------------------------------------------
# STEP 5 — Extract beta time series for all training dates
# ---------------------------------------------------------------------------
def extract_betas_ns(country_matrix, tau, lam):
    betas = []
    for date, row in country_matrix.iterrows():
        b, _, _ = fit_ns(row.values, tau, lam)
        betas.append([date] + b.tolist())
    df = pd.DataFrame(betas, columns=["date", "beta0", "beta1", "beta2"])
    return df.set_index("date")

def extract_betas_nss(country_matrix, tau, lam1, lam2):
    betas = []
    for date, row in country_matrix.iterrows():
        b, _, _ = fit_nss(row.values, tau, lam1, lam2)
        betas.append([date] + b.tolist())
    df = pd.DataFrame(betas, columns=["date", "beta0", "beta1", "beta2", "beta3"])
    return df.set_index("date")


# ---------------------------------------------------------------------------
# STEP 6 — AR(1) and VAR(1) forecasting of beta factors
# ---------------------------------------------------------------------------
def ar1_forecast(beta_train, h=1):
    """
    Fit independent AR(1) to each beta column.
    Returns (point_forecast, std_error) as arrays over columns.
    """
    from statsmodels.tsa.ar_model import AutoReg
    forecasts = []
    stds      = []
    for col in beta_train.columns:
        series = beta_train[col].dropna()
        if len(series) < 5:
            forecasts.append(np.nan)
            stds.append(np.nan)
            continue
        try:
            model  = AutoReg(series, lags=1, old_names=False).fit()
            fc     = model.forecast(steps=h)
            forecasts.append(fc.iloc[-1])
            # Forecast std: use residual std scaled by sqrt(h) as approximation
            stds.append(np.std(model.resid) * np.sqrt(h))
        except Exception:
            forecasts.append(np.nan)
            stds.append(np.nan)
    return np.array(forecasts), np.array(stds)

def var1_forecast(beta_train, h=1):
    """
    Fit VAR(1) to all beta columns jointly.
    Returns (point_forecast, forecast_covariance_matrix).
    """
    data = beta_train.dropna()
    if len(data) < 10:
        k = beta_train.shape[1]
        return np.full(k, np.nan), np.eye(k) * np.nan
    try:
        model   = VAR(data)
        results = model.fit(maxlags=1, ic=None)
        fc_res  = results.forecast_interval(data.values, steps=h, alpha=1-ALPHA)
        # fc_res returns (forecast, lower, upper) — shape (h, k)
        fc_mean = fc_res[0][-1]   # last step point forecast
        # Residual covariance for interval width
        sigma   = results.sigma_u
        return fc_mean, sigma
    except Exception:
        k = beta_train.shape[1]
        return np.full(k, np.nan), np.eye(k) * np.nan


# ---------------------------------------------------------------------------
# STEP 7 — Reconstruct yield curve from beta forecast
# ---------------------------------------------------------------------------
def reconstruct_ns(betas_fc, tau, lam):
    """betas_fc: array [b0, b1, b2]"""
    L, S, C = ns_loadings(tau, lam)
    return betas_fc[0]*L + betas_fc[1]*S + betas_fc[2]*C

def reconstruct_nss(betas_fc, tau, lam1, lam2):
    """betas_fc: array [b0, b1, b2, b3]"""
    L, S, C1, C2 = nss_loadings(tau, lam1, lam2)
    return betas_fc[0]*L + betas_fc[1]*S + betas_fc[2]*C1 + betas_fc[3]*C2


# ---------------------------------------------------------------------------
# STEP 8 — Compute prediction intervals
#
# For AR: intervals use residual std of each beta, propagated through loadings
# For VAR: use forecast covariance matrix propagated through loadings
# ---------------------------------------------------------------------------
def ns_interval_ar(betas_std, tau, lam, alpha=0.95):
    from scipy.stats import norm
    z = norm.ppf(0.5 + alpha/2)   # ~1.96 for 95%
    L, S, C = ns_loadings(tau, lam)
    # Pointwise std of fitted yield: sqrt(L^2*s0^2 + S^2*s1^2 + C^2*s2^2)
    var_y = (L*betas_std[0])**2 + (S*betas_std[1])**2 + (C*betas_std[2])**2
    half_width = z * np.sqrt(var_y)
    return half_width

def ns_interval_var(sigma_betas, tau, lam, alpha=0.95):
    from scipy.stats import norm
    z = norm.ppf(0.5 + alpha/2)
    L, S, C = ns_loadings(tau, lam)
    W = np.column_stack([L, S, C])   # (150, 3)
    # Var of each yield = w_tau @ Sigma @ w_tau
    var_y = np.array([W[i] @ sigma_betas @ W[i] for i in range(len(tau))])
    half_width = z * np.sqrt(np.maximum(var_y, 0))
    return half_width

def nss_interval_ar(betas_std, tau, lam1, lam2, alpha=0.95):
    from scipy.stats import norm
    z = norm.ppf(0.5 + alpha/2)
    L, S, C1, C2 = nss_loadings(tau, lam1, lam2)
    var_y = ((L*betas_std[0])**2 + (S*betas_std[1])**2 +
             (C1*betas_std[2])**2 + (C2*betas_std[3])**2)
    return z * np.sqrt(var_y)

def nss_interval_var(sigma_betas, tau, lam1, lam2, alpha=0.95):
    from scipy.stats import norm
    z = norm.ppf(0.5 + alpha/2)
    L, S, C1, C2 = nss_loadings(tau, lam1, lam2)
    W = np.column_stack([L, S, C1, C2])
    var_y = np.array([W[i] @ sigma_betas @ W[i] for i in range(len(tau))])
    return z * np.sqrt(np.maximum(var_y, 0))


# ---------------------------------------------------------------------------
# STEP 9 — Metrics
# ---------------------------------------------------------------------------
def compute_metrics(actuals, forecasts, lowers, uppers):
    """
    actuals, forecasts, lowers, uppers: lists of arrays (one per test date per country)
    Returns dict with MSE, MAE, PICP, MPIW
    """
    all_err, all_abs, all_cov, all_width = [], [], [], []
    for y, yhat, lb, ub in zip(actuals, forecasts, lowers, uppers):
        mask = ~np.isnan(y) & ~np.isnan(yhat) & ~np.isnan(lb) & ~np.isnan(ub)
        if mask.sum() == 0:
            continue
        err = y[mask] - yhat[mask]
        all_err.extend(err**2)
        all_abs.extend(np.abs(err))
        all_cov.extend(((y[mask] >= lb[mask]) & (y[mask] <= ub[mask])).astype(float))
        all_width.extend(ub[mask] - lb[mask])

    return {
        "MSE" : np.mean(all_err)   * 1e5,   # scaled as in paper
        "MAE" : np.mean(all_abs)   * 1e2,   # scaled as in paper
        "PICP": np.mean(all_cov),
        "MPIW": np.mean(all_width),
    }


# ---------------------------------------------------------------------------
# STEP 10 — Main evaluation loop over all countries and test dates
# ---------------------------------------------------------------------------
tau = np.array(maturities, dtype=float)

test_dates = [d for d in dates if d >= TEST_START]
train_dates = [d for d in dates if d <= TRAIN_END]

print(f"Fitting models for {len(countries)} countries ...")
print(f"Training on {len(train_dates)} months, testing on {len(test_dates)} months\n")

# Storage for all predictions
results = {
    "NS_AR" : {"actuals": [], "forecasts": [], "lowers": [], "uppers": []},
    "NS_VAR": {"actuals": [], "forecasts": [], "lowers": [], "uppers": []},
    "NSS_AR": {"actuals": [], "forecasts": [], "lowers": [], "uppers": []},
    "NSS_VAR":{"actuals": [], "forecasts": [], "lowers": [], "uppers": []},
}

for ci, country in enumerate(countries):
    print(f"  [{ci+1:02d}/{len(countries)}] {country} ...", end=" ", flush=True)

    try:
        cm = get_country_matrix(country)

        # Estimate lambdas on training data
        lam_ns         = estimate_lambda_ns(cm, tau)
        lam1_nss, lam2_nss = estimate_lambda_nss(cm, tau)

        # Extract beta time series for ALL dates (train+test)
        betas_ns  = extract_betas_ns(cm, tau, lam_ns)
        betas_nss = extract_betas_nss(cm, tau, lam1_nss, lam2_nss)

        # For each test date, use expanding window: train on all dates before it
        for test_date in test_dates:
            # Actual yields on test date
            actual = cm.loc[test_date].values if test_date in cm.index else np.full(150, np.nan)

            # Training betas: all dates strictly before test_date
            bt_ns  = betas_ns[betas_ns.index  < test_date]
            bt_nss = betas_nss[betas_nss.index < test_date]

            if len(bt_ns) < 5:
                continue

            # --- NS AR ---
            fc_ns_ar, std_ns_ar = ar1_forecast(bt_ns)
            yhat_ns_ar = reconstruct_ns(fc_ns_ar, tau, lam_ns)
            hw_ns_ar   = ns_interval_ar(std_ns_ar, tau, lam_ns)
            results["NS_AR"]["actuals"].append(actual)
            results["NS_AR"]["forecasts"].append(yhat_ns_ar)
            results["NS_AR"]["lowers"].append(yhat_ns_ar - hw_ns_ar)
            results["NS_AR"]["uppers"].append(yhat_ns_ar + hw_ns_ar)

            # --- NS VAR ---
            fc_ns_var, sigma_ns_var = var1_forecast(bt_ns)
            yhat_ns_var = reconstruct_ns(fc_ns_var, tau, lam_ns)
            hw_ns_var   = ns_interval_var(sigma_ns_var, tau, lam_ns)
            results["NS_VAR"]["actuals"].append(actual)
            results["NS_VAR"]["forecasts"].append(yhat_ns_var)
            results["NS_VAR"]["lowers"].append(yhat_ns_var - hw_ns_var)
            results["NS_VAR"]["uppers"].append(yhat_ns_var + hw_ns_var)

            # --- NSS AR ---
            fc_nss_ar, std_nss_ar = ar1_forecast(bt_nss)
            yhat_nss_ar = reconstruct_nss(fc_nss_ar, tau, lam1_nss, lam2_nss)
            hw_nss_ar   = nss_interval_ar(std_nss_ar, tau, lam1_nss, lam2_nss)
            results["NSS_AR"]["actuals"].append(actual)
            results["NSS_AR"]["forecasts"].append(yhat_nss_ar)
            results["NSS_AR"]["lowers"].append(yhat_nss_ar - hw_nss_ar)
            results["NSS_AR"]["uppers"].append(yhat_nss_ar + hw_nss_ar)

            # --- NSS VAR ---
            fc_nss_var, sigma_nss_var = var1_forecast(bt_nss)
            yhat_nss_var = reconstruct_nss(fc_nss_var, tau, lam1_nss, lam2_nss)
            hw_nss_var   = nss_interval_var(sigma_nss_var, tau, lam1_nss, lam2_nss)
            results["NSS_VAR"]["actuals"].append(actual)
            results["NSS_VAR"]["forecasts"].append(yhat_nss_var)
            results["NSS_VAR"]["lowers"].append(yhat_nss_var - hw_nss_var)
            results["NSS_VAR"]["uppers"].append(yhat_nss_var + hw_nss_var)

        print("done")

    except Exception as exc:
        print(f"ERROR: {exc}")
        continue


# ---------------------------------------------------------------------------
# STEP 11 — Compute and print metrics table
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESULTS TABLE  (compare with paper Table 1)")
print("MSE scaled x1e5, MAE scaled x1e2 — same as paper")
print("=" * 65)
print(f"{'Model':<12} {'MSE':>8} {'MAE':>8} {'PICP':>8} {'MPIW':>8}")
print("-" * 65)

metrics_rows = []
for model_name, data in results.items():
    m = compute_metrics(
        data["actuals"], data["forecasts"], data["lowers"], data["uppers"]
    )
    print(f"{model_name:<12} {m['MSE']:>8.4f} {m['MAE']:>8.4f} "
          f"{m['PICP']:>8.4f} {m['MPIW']:>8.4f}")
    metrics_rows.append({"Model": model_name, **m})

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv(OUTPUT_DIR / "benchmark_metrics.csv", index=False)
print(f"\nSaved to: {OUTPUT_DIR}/benchmark_metrics.csv")

print("\nPaper Table 1 reference:")
paper = [
    ("NS AR",  0.7433, 0.4496, 0.9984, 0.0540),
    ("NS VAR", 0.4977, 0.3492, 0.7288, 0.0080),
    ("NSS AR", 0.5379, 0.3709, 0.9987, 0.4253),
    ("NSS VAR",0.4626, 0.3226, 0.7462, 0.0307),
]
print(f"{'Model':<12} {'MSE':>8} {'MAE':>8} {'PICP':>8} {'MPIW':>8}")
print("-" * 65)
for row in paper:
    print(f"{row[0]:<12} {row[1]:>8.4f} {row[2]:>8.4f} {row[3]:>8.4f} {row[4]:>8.4f}")


# ---------------------------------------------------------------------------
# STEP 12 — Save beta time series (needed for Phase 3 model interpretation)
# ---------------------------------------------------------------------------
print("\nSaving beta time series for all countries ...")
all_betas_ns  = []
all_betas_nss = []

for country in countries:
    try:
        cm = get_country_matrix(country)
        lam_ns = estimate_lambda_ns(cm, tau)
        lam1, lam2 = estimate_lambda_nss(cm, tau)

        b_ns  = extract_betas_ns(cm, tau, lam_ns).reset_index()
        b_ns["country"] = country
        b_ns["lambda"]  = lam_ns
        all_betas_ns.append(b_ns)

        b_nss = extract_betas_nss(cm, tau, lam1, lam2).reset_index()
        b_nss["country"] = country
        b_nss["lambda1"] = lam1
        b_nss["lambda2"] = lam2
        all_betas_nss.append(b_nss)
    except Exception:
        continue

pd.concat(all_betas_ns,  ignore_index=True).to_csv(OUTPUT_DIR / "betas_ns.csv",  index=False)
pd.concat(all_betas_nss, ignore_index=True).to_csv(OUTPUT_DIR / "betas_nss.csv", index=False)
print(f"  Saved: {OUTPUT_DIR}/betas_ns.csv")
print(f"  Saved: {OUTPUT_DIR}/betas_nss.csv")


# ---------------------------------------------------------------------------
# STEP 13 — Quick diagnostic plot: Euro yield curve fit for Dec 2020
# ---------------------------------------------------------------------------
print("\nGenerating diagnostic plot ...")
try:
    cm_euro = get_country_matrix("Euro")
    lam_euro = estimate_lambda_ns(cm_euro, tau)
    row = cm_euro.loc[pd.Timestamp("2020-12-31")]
    betas, fitted, _ = fit_ns(row.values, tau, lam_euro)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(tau, row.values, "o", markersize=3, label="Actual", color="steelblue")
    ax.plot(tau, fitted, "-", label=f"NS fit (λ={lam_euro:.4f})", color="tomato", lw=2)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Spot rate")
    ax.set_title("Euro yield curve — NS fit, Dec 2020")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "euro_ns_fit_dec2020.png", dpi=150)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/euro_ns_fit_dec2020.png")
except Exception as exc:
    print(f"  Plot skipped: {exc}")

print("\nPhase 1 complete. Next: run phase2_deepyc.py")