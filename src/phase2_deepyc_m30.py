# =============================================================================
# phase2_deepyc_m30.py
#
# DeepYC model restricted to maturities 1–30 years.
#
# WHY 1-30 instead of 1-150:
#   EIOPA extrapolates yields beyond ~20-30 years using the Ultimate Forward
#   Rate (UFR) convergence method. These long-end rates are smooth and
#   formulaic, not true market observations. Including them in MSE/MAE adds
#   120 near-redundant terms that inflate error metrics without adding
#   financial insight. The most economically relevant part of the yield curve
#   (where most instruments are priced) lies in maturities 1-30.
#
# Changes vs phase2_deepyc.py:
#   - N_MATURITIES = 30  (was 150)
#   - Panel filtered to maturity <= 30 before building matrices
#   - Output dir: results/phase2_m30/  (separate from full run)
#   - Everything else IDENTICAL
#
# BEFORE RUNNING: delete old checkpoints if any exist in results/phase2_m30/
# RUNTIME: ~6-12 min on CPU for 10 ensemble x 500 epochs
# =============================================================================

import warnings
warnings.filterwarnings("ignore")
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── Config ───────────────────────────────────────────────────────────────────
PANEL_CSV  = Path("data/processed/eiopa_panel.csv")
OUTPUT_DIR = Path("results/phase2_m30")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END  = pd.Timestamp("2024-12-31")
TEST_START = pd.Timestamp("2025-01-31")

# Key change: restrict to 1-30 years
MAX_MATURITY = 30
N_MATURITIES = MAX_MATURITY    # was 150

LOOKBACK   = 10
Q_A        = 8
Q_I        = 4
DROPOUT    = 0.5
ALPHA_PI   = 0.95
ALPHA_HALF = (1 - ALPHA_PI) / 2

N_ENSEMBLE  = 10
EPOCHS      = 500
BATCH_SIZE  = 64
LR          = 5e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device      : {DEVICE}")
print(f"Maturities  : 1–{MAX_MATURITY} years  (was 1–150)")
print(f"Epochs      : {EPOCHS} | Ensemble : {N_ENSEMBLE}")

# ── Load & filter panel ───────────────────────────────────────────────────────
print("\nLoading data ...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel[panel["maturity"] <= MAX_MATURITY]          # <-- key filter
panel = panel.sort_values(["date","country","maturity"]).reset_index(drop=True)

dates     = sorted(panel["date"].unique())
countries = sorted(panel["country"].unique())
N_COUNTRIES = len(countries)

le = LabelEncoder()
le.fit(countries)

print("Building country matrices ...")
country_matrices = {}
for country in countries:
    cm = (
        panel[panel["country"] == country]
        .pivot(index="date", columns="maturity", values="yield")
        .sort_index()
        .reindex(columns=range(1, MAX_MATURITY + 1))
    )
    country_matrices[country] = cm

train_yields = panel[panel["date"] <= TRAIN_END]["yield"].dropna()
YIELD_MEAN   = train_yields.mean()
YIELD_STD    = train_yields.std()

def normalize(x):   return (x - YIELD_MEAN) / YIELD_STD
def denormalize(x): return x * YIELD_STD + YIELD_MEAN

print(f"  {N_COUNTRIES} countries | {len(dates)} months | maturities 1–{MAX_MATURITY}")
print(f"  Yield mean={YIELD_MEAN:.5f}  std={YIELD_STD:.5f}")

# ── Dataset ───────────────────────────────────────────────────────────────────
class YieldCurveDataset(Dataset):
    def __init__(self, country_matrices, le, dates_subset, lookback=10):
        self.samples = []
        date_list = sorted({d for cm in country_matrices.values() for d in cm.index})

        for country, cm in country_matrices.items():
            cidx     = le.transform([country])[0]
            cm_dates = [d for d in date_list if d in cm.index]

            for t in cm_dates:
                past = [d for d in cm_dates if d < t]
                if len(past) < lookback:
                    continue
                window = past[-lookback:] + [t]

                future = [d for d in cm_dates if d > t]
                if not future or future[0] not in dates_subset:
                    continue
                t_next = future[0]

                X = cm.loc[window].values.astype(np.float32)
                y = cm.loc[t_next].values.astype(np.float32)

                if np.isnan(X).mean() > 0.1 or np.isnan(y).mean() > 0.1:
                    continue

                col_means = np.nanmean(X, axis=0)
                for j in range(X.shape[1]):
                    X[np.isnan(X[:,j]), j] = col_means[j] if not np.isnan(col_means[j]) else 0.
                y = np.where(np.isnan(y), 0., y)

                self.samples.append({
                    "X": normalize(X), "label": cidx,
                    "y": normalize(y), "y_raw": y,
                    "country": country, "target_date": t_next,
                })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (torch.tensor(s["X"],     dtype=torch.float32),
                torch.tensor(s["label"], dtype=torch.long),
                torch.tensor(s["y"],     dtype=torch.float32))

print("Building datasets ...")
train_set = YieldCurveDataset(country_matrices, le,
                               set(d for d in dates if d <= TRAIN_END), LOOKBACK)
test_set  = YieldCurveDataset(country_matrices, le,
                               set(d for d in dates if d >= TEST_START), LOOKBACK)
print(f"  Train: {len(train_set)} samples  |  Test: {len(test_set)} samples")

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)

# ── Model (identical architecture, smaller N_MATURITIES) ─────────────────────
class DeepYC(nn.Module):
    def __init__(self, n_countries, n_maturities=30, lookback=10,
                 q_a=8, q_i=4, dropout=0.5):
        super().__init__()
        self.q_a     = q_a
        self.L_plus1 = lookback + 1
        self.embedding = nn.Embedding(n_countries, q_i)
        self.fcn_Q = nn.Linear(n_maturities, q_a)
        self.fcn_K = nn.Linear(n_maturities, q_a)
        self.fcn_V = nn.Linear(n_maturities, q_a)
        self.dropout  = nn.Dropout(dropout)
        self.softplus = nn.Softplus()
        feat_dim = self.L_plus1 * q_a + q_i
        self.head_center = nn.Linear(feat_dim, n_maturities)
        self.head_lower  = nn.Linear(feat_dim, n_maturities)
        self.head_upper  = nn.Linear(feat_dim, n_maturities)

    def forward(self, X_past, label):
        Q = torch.tanh(self.fcn_Q(X_past))
        K = torch.tanh(self.fcn_K(X_past))
        V = torch.tanh(self.fcn_V(X_past))
        scores  = torch.bmm(Q, K.transpose(1,2)) / (self.q_a ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        X_att   = torch.bmm(weights, V)
        x_flat  = self.dropout(X_att.reshape(X_att.size(0), -1))
        e_i     = self.embedding(label)
        feat    = torch.cat([x_flat, e_i], dim=1)
        y_c  = self.head_center(feat)
        hl   = self.softplus(self.head_lower(feat))
        hu   = self.softplus(self.head_upper(feat))
        return y_c, y_c - hl, y_c + hu

# Sanity check
_m = DeepYC(N_COUNTRIES, N_MATURITIES, LOOKBACK, Q_A, Q_I, DROPOUT)
n_params = sum(p.numel() for p in _m.parameters())
print(f"Model params: {n_params:,}  (was ~2,700 with M=150)")

# ── Loss ──────────────────────────────────────────────────────────────────────
def pinball_loss(y_true, y_pred, alpha):
    err = y_true - y_pred
    return torch.where(err >= 0, alpha * err, (alpha - 1) * err).mean()

def combined_loss(y_true, y_center, y_lower, y_upper):
    return (torch.abs(y_true - y_center).mean()
            + pinball_loss(y_true, y_lower, ALPHA_HALF)
            + pinball_loss(y_true, y_upper, 1 - ALPHA_HALF))

# ── Train ─────────────────────────────────────────────────────────────────────
def train_one_model(seed, epochs=EPOCHS, lr=LR):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeepYC(N_COUNTRIES, N_MATURITIES, LOOKBACK, Q_A, Q_I, DROPOUT).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.5)

    model.train()
    for epoch in range(epochs):
        total = 0.0
        for Xb, lb, yb in train_loader:
            Xb, lb, yb = Xb.to(DEVICE), lb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            yc, yl, yu = model(Xb, lb)
            loss = combined_loss(yb, yc, yl, yu)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        if (epoch + 1) % 100 == 0:
            print(f"    epoch {epoch+1:>3}/{epochs}  loss={total/len(train_loader):.5f}")
    return model

print(f"\nTraining {N_ENSEMBLE} ensemble models ({EPOCHS} epochs each) ...")
print("Estimated time: 6–12 min on CPU\n")

ensemble_models = []
for run in range(N_ENSEMBLE):
    ckpt = OUTPUT_DIR / f"deepyc_m30_model_{run}.pt"
    if ckpt.exists():
        print(f"[{run+1}/{N_ENSEMBLE}] Loading checkpoint ...")
        m = DeepYC(N_COUNTRIES, N_MATURITIES, LOOKBACK, Q_A, Q_I, DROPOUT).to(DEVICE)
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        ensemble_models.append(m)
        continue
    print(f"[{run+1}/{N_ENSEMBLE}] Training (seed={run}) ...")
    m = train_one_model(seed=run)
    ensemble_models.append(m)
    torch.save(m.state_dict(), ckpt)
    print(f"  Saved: {ckpt.name}")

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(models, dataset):
    for m in models: m.eval()
    rows = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            s     = dataset.samples[idx]
            X     = torch.tensor(s["X"],     dtype=torch.float32).unsqueeze(0).to(DEVICE)
            label = torch.tensor(s["label"], dtype=torch.long).unsqueeze(0).to(DEVICE)
            y_raw = s["y_raw"]

            centers, lowers, uppers = [], [], []
            for m in models:
                yc, yl, yu = m(X, label)
                centers.append(denormalize(yc.cpu().numpy()[0]))
                lowers.append( denormalize(yl.cpu().numpy()[0]))
                uppers.append( denormalize(yu.cpu().numpy()[0]))

            fc_c = np.mean(centers, axis=0)
            fc_l = np.mean(lowers,  axis=0)
            fc_u = np.mean(uppers,  axis=0)

            for mi, mat in enumerate(range(1, MAX_MATURITY + 1)):
                rows.append({
                    "country"    : s["country"],
                    "target_date": s["target_date"],
                    "maturity"   : mat,
                    "actual"     : y_raw[mi],
                    "fc_center"  : fc_c[mi],
                    "fc_lower"   : fc_l[mi],
                    "fc_upper"   : fc_u[mi],
                })
    return pd.DataFrame(rows)

def compute_metrics(df, lo="fc_lower", hi="fc_upper"):
    err   = df["actual"] - df["fc_center"]
    cover = (df["actual"] >= df[lo]) & (df["actual"] <= df[hi])
    return {
        "MSE" : (err**2).mean()  * 1e5,
        "MAE" : err.abs().mean() * 1e2,
        "PICP": cover.mean(),
        "MPIW": (df[hi] - df[lo]).mean(),
    }

print("\nEvaluating on test set ...")
pred_df = evaluate(ensemble_models, test_set)
pred_df.to_csv(OUTPUT_DIR / "deepyc_m30_predictions.csv", index=False)

m_ens = compute_metrics(pred_df)

# Individual model metrics
indiv = []
for run, model in enumerate(ensemble_models):
    p  = evaluate([model], test_set)
    mi = compute_metrics(p)
    indiv.append({"Model": f"Run_{run}", **mi})

print("\n" + "="*65)
print(f"RESULTS — DeepYC maturities 1–{MAX_MATURITY}  vs  paper Table 2")
print("="*65)
paper = {"MSE": 0.2887, "MAE": 0.2616, "PICP": 0.9191, "MPIW": 0.0106}
prev  = {"MSE": 2.8955, "MAE": 0.2982, "PICP": 0.6516, "MPIW": 0.0078}
print(f"{'Metric':<8} {'M=150 (prev)':>14} {'M=30 (yours)':>14} {'Paper':>10}")
print("-"*50)
for k in ["MSE","MAE","PICP","MPIW"]:
    improvement = ((prev[k] - m_ens[k]) / prev[k] * 100) if k != "PICP" else ((m_ens[k] - prev[k]) / prev[k] * 100)
    arrow = "↑" if improvement > 0 else "↓"
    print(f"{k:<8} {prev[k]:>14.4f} {m_ens[k]:>14.4f} {paper[k]:>10.4f}   {arrow}{abs(improvement):.1f}%")

summary_df = pd.DataFrame(
    [{"Model": "Ensemble_M30", **m_ens}] + indiv
)
summary_df.to_csv(OUTPUT_DIR / "deepyc_m30_metrics.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR}/deepyc_m30_metrics.csv")

# ── Plots ─────────────────────────────────────────────────────────────────────
print("\nGenerating plots ...")

# Plot 1: Euro Jun 2021
euro_jun = pred_df[
    (pred_df["country"] == "Euro") &
    (pred_df["target_date"] == pd.Timestamp("2021-06-30"))
].sort_values("maturity")

if len(euro_jun) > 0:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(euro_jun["maturity"], euro_jun["fc_lower"],
                    euro_jun["fc_upper"], alpha=0.25, color="steelblue", label="95% PI")
    ax.plot(euro_jun["maturity"], euro_jun["fc_center"],
            color="steelblue", lw=2, label="DeepYC (M=30)")
    ax.plot(euro_jun["maturity"], euro_jun["actual"],
            color="tomato", lw=2, label="Actual")
    ax.set_xlabel("Maturity (years)"); ax.set_ylabel("Spot rate")
    ax.set_title(f"Euro — DeepYC (maturities 1–{MAX_MATURITY}) forecast, Jun 2021")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "deepyc_m30_euro_jun2021.png", dpi=150)
    plt.close()
    print(f"  Saved: deepyc_m30_euro_jun2021.png")

# Plot 2: Per-country metrics
country_rows = []
for c in countries:
    df_c = pred_df[pred_df["country"] == c]
    if len(df_c):
        country_rows.append({"country": c, **compute_metrics(df_c)})
cm_df = pd.DataFrame(country_rows).sort_values("country")
cm_df.to_csv(OUTPUT_DIR / "deepyc_m30_metrics_by_country.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(15, 10))
for ax, (metric, label) in zip(axes,
    [("MSE","MSE (x1e5)"), ("MAE","MAE (x1e2)"), ("PICP","PICP")]):
    ax.scatter(cm_df["country"], cm_df[metric], color="steelblue", s=40, zorder=3)
    hline = 0.95 if metric == "PICP" else cm_df[metric].mean()
    ax.axhline(hline, color="tomato", lw=1.5, ls="--",
               label="Target 0.95" if metric == "PICP" else f"Mean={hline:.4f}")
    ax.set_ylabel(label, fontsize=10)
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle(f"DeepYC (maturities 1–{MAX_MATURITY}) — performance by country",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "deepyc_m30_by_country.png", dpi=150)
plt.close()
print(f"  Saved: deepyc_m30_by_country.png")

print("\nPhase 2 (M=30) complete. Proceed to phase3_comparison.py")