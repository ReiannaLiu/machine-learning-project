# =============================================================================
# phase2_deepyc.py
#
# Implements the DeepYC model from Richman & Scognamiglio (2024):
#   "Multiple Yield Curve Modeling and Forecasting using Deep Learning"
#
# Architecture (Section 4 of paper):
#   1. Embedding layer  : encodes curve family (country) as learned vector
#   2. Time-distributed FCN : maps each past yield curve -> Q, K, V matrices
#   3. Self-attention   : softmax(Q K^T / sqrt(d)) V  -> feature matrix X
#   4. Flatten + Dropout
#   5. Three output FCN heads:
#        - central estimate  (MAE loss, gamma=1)
#        - lower quantile    (pinball loss, alpha/2)
#        - upper quantile    (pinball loss, 1-alpha/2)
#      Quantile crossing avoided by construction (eq 4.2, 4.3)
#
# Trained on: Dec 2015 – Dec 2020 (61 months)
# Tested on:  Jan 2021 – Dec 2021 (12 months)
#
# INSTALL:
#   pip install torch pandas numpy matplotlib scikit-learn
#
# RUNTIME:  ~15-30 min on CPU for 10 ensemble members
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
import matplotlib.ticker as mtick
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
PANEL_CSV  = Path("data/processed/eiopa_panel.csv")
OUTPUT_DIR = Path("results/phase2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END  = pd.Timestamp("2024-12-31")
TEST_START = pd.Timestamp("2025-01-31")

# Model hyperparameters (match paper Section 5)
LOOKBACK    = 10      # L: number of past months fed as input
N_MATURITIES = 150   # M: maturities 1..150
Q_A         = 8      # attention dimension (paper: q_A = 8)
Q_I         = 4      # embedding dimension for country label
DROPOUT     = 0.5    # paper: p_att = 0.5
ALPHA_PI    = 0.95   # prediction interval coverage
ALPHA_HALF  = (1 - ALPHA_PI) / 2   # 0.025

N_ENSEMBLE  = 10     # paper trains 10 models, averages predictions
EPOCHS      = 500
BATCH_SIZE  = 64
LR          = 5e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# =============================================================================
# STEP 1 — Load & prepare data
# =============================================================================
print("\nLoading data ...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel.sort_values(["date","country","maturity"]).reset_index(drop=True)

dates     = sorted(panel["date"].unique())
countries = sorted(panel["country"].unique())
N_COUNTRIES = len(countries)

# Encode country labels as integers 0..N_COUNTRIES-1
le = LabelEncoder()
le.fit(countries)

# Pivot: for each country, a (T x M) matrix
# country_matrices[country] = DataFrame(index=date, columns=1..150)
print("Building country matrices ...")
country_matrices = {}
for country in countries:
    cm = (
        panel[panel["country"] == country]
        .pivot(index="date", columns="maturity", values="yield")
        .sort_index()
        .reindex(columns=range(1, 151))
    )
    country_matrices[country] = cm

# Compute global mean and std for normalization (on training data only)
all_train_yields = panel[panel["date"] <= TRAIN_END]["yield"].dropna()
YIELD_MEAN = all_train_yields.mean()
YIELD_STD  = all_train_yields.std()
print(f"Yield mean (train): {YIELD_MEAN:.5f}  std: {YIELD_STD:.5f}")

def normalize(x):
    return (x - YIELD_MEAN) / YIELD_STD

def denormalize(x):
    return x * YIELD_STD + YIELD_MEAN


# =============================================================================
# STEP 2 — Dataset
# =============================================================================
class YieldCurveDataset(Dataset):
    """
    Each sample:
      X_past  : (L+1, M) normalized yield curves at t-L, ..., t
      label   : int — country index
      y_target: (M,)  normalized yield curve at t+1
      date_t  : the date of the LAST input step (t)
    """
    def __init__(self, country_matrices, le, dates_subset, lookback=10):
        self.samples = []
        date_list = sorted(set(d for cm in country_matrices.values() for d in cm.index))

        for country, cm in country_matrices.items():
            country_idx = le.transform([country])[0]
            cm_dates = [d for d in date_list if d in cm.index]

            for i, t in enumerate(cm_dates):
                # Need L past steps before t, plus t itself, plus t+1 as target
                past_dates = [d for d in cm_dates if d < t]
                if len(past_dates) < lookback:
                    continue
                window_dates = past_dates[-lookback:] + [t]  # length L+1

                # Target: next date after t
                future = [d for d in cm_dates if d > t]
                if not future:
                    continue
                t_next = future[0]

                # Only include if t_next is in dates_subset (train or test)
                if t_next not in dates_subset:
                    continue

                X = cm.loc[window_dates].values.astype(np.float32)   # (L+1, M)
                y = cm.loc[t_next].values.astype(np.float32)         # (M,)

                # Skip if too many NaNs
                if np.isnan(X).mean() > 0.1 or np.isnan(y).mean() > 0.1:
                    continue

                # Fill remaining NaNs with column mean
                col_means = np.nanmean(X, axis=0)
                for j in range(X.shape[1]):
                    mask = np.isnan(X[:, j])
                    X[mask, j] = col_means[j] if not np.isnan(col_means[j]) else 0.0
                y = np.where(np.isnan(y), 0.0, y)

                self.samples.append({
                    "X"          : normalize(X),
                    "label"      : country_idx,
                    "y"          : normalize(y),
                    "y_raw"      : y,
                    "country"    : country,
                    "target_date": t_next,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            torch.tensor(s["X"],     dtype=torch.float32),
            torch.tensor(s["label"], dtype=torch.long),
            torch.tensor(s["y"],     dtype=torch.float32),
        )


print("Building datasets ...")
train_date_set = set(d for d in dates if d <= TRAIN_END)
test_date_set  = set(d for d in dates if d >= TEST_START)

train_dataset = YieldCurveDataset(country_matrices, le, train_date_set, LOOKBACK)
test_dataset  = YieldCurveDataset(country_matrices, le, test_date_set,  LOOKBACK)

print(f"  Train samples: {len(train_dataset)}")
print(f"  Test  samples: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# =============================================================================
# STEP 3 — DeepYC Model
# =============================================================================
class DeepYC(nn.Module):
    """
    Implements Figure 1 & 2 of Richman & Scognamiglio (2024).

    Forward pass:
      1. Embedding: country label -> e_I in R^{q_I}
      2. Time-distributed FCN: each row of Y_{t-L:t} -> Q, K, V in R^{q_A}
      3. Self-attention: X = softmax(Q K^T / sqrt(q_A)) V  -> (L+1, q_A)
      4. Flatten X to vector x of dim (L+1)*q_A, apply dropout
      5. Three output heads (all take concat of x and e_I):
           - y_hat      (central estimate, linear activation)
           - lower half (positive activation -> subtract from y_hat)
           - upper half (positive activation -> add to y_hat)
    """
    def __init__(self, n_countries, n_maturities=150, lookback=10,
                 q_a=8, q_i=4, dropout=0.5):
        super().__init__()
        self.q_a   = q_a
        self.L_plus1 = lookback + 1   # number of time steps in input window

        # ── Embedding for country label ───────────────────────────────────
        self.embedding = nn.Embedding(n_countries, q_i)

        # ── Time-distributed FCNs for Q, K, V ────────────────────────────
        # Applied to each of the L+1 yield curves independently
        self.fcn_Q = nn.Linear(n_maturities, q_a)
        self.fcn_K = nn.Linear(n_maturities, q_a)
        self.fcn_V = nn.Linear(n_maturities, q_a)

        # ── Dropout on flattened attention output ─────────────────────────
        self.dropout = nn.Dropout(dropout)

        # ── Three output heads ────────────────────────────────────────────
        feat_dim = self.L_plus1 * q_a + q_i   # flattened attn + embedding

        self.head_center = nn.Linear(feat_dim, n_maturities)
        self.head_lower  = nn.Linear(feat_dim, n_maturities)
        self.head_upper  = nn.Linear(feat_dim, n_maturities)

        # Positive activation for half-widths (ensures no crossing)
        self.softplus = nn.Softplus()

    def forward(self, X_past, label):
        """
        X_past : (batch, L+1, M)   normalized past yield curves
        label  : (batch,)          country index
        Returns: (y_center, y_lower, y_upper)  each (batch, M)
        """
        B = X_past.size(0)

        # ── 1. Compute Q, K, V matrices ───────────────────────────────────
        # Apply same linear to each time step (time-distributed)
        # X_past: (B, L+1, M)  →  Q,K,V each (B, L+1, q_A)
        Q = torch.tanh(self.fcn_Q(X_past))
        K = torch.tanh(self.fcn_K(X_past))
        V = torch.tanh(self.fcn_V(X_past))

        # ── 2. Scaled dot-product self-attention ──────────────────────────
        # scores: (B, L+1, L+1)
        scores  = torch.bmm(Q, K.transpose(1, 2)) / (self.q_a ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        # X_att: (B, L+1, q_A)
        X_att   = torch.bmm(weights, V)

        # ── 3. Flatten and apply dropout ──────────────────────────────────
        x_flat = X_att.reshape(B, -1)           # (B, (L+1)*q_A)
        x_drop = self.dropout(x_flat)

        # ── 4. Country embedding ──────────────────────────────────────────
        e_i = self.embedding(label)              # (B, q_I)

        # ── 5. Concatenate features ───────────────────────────────────────
        feat = torch.cat([x_drop, e_i], dim=1)  # (B, (L+1)*q_A + q_I)

        # ── 6. Three output heads ─────────────────────────────────────────
        y_center    = self.head_center(feat)                       # (B, M)
        half_lower  = self.softplus(self.head_lower(feat))         # (B, M) > 0
        half_upper  = self.softplus(self.head_upper(feat))         # (B, M) > 0

        y_lower = y_center - half_lower   # guaranteed < y_center (no crossing)
        y_upper = y_center + half_upper   # guaranteed > y_center

        return y_center, y_lower, y_upper


# =============================================================================
# STEP 4 — Loss function (eq 4.4 of paper)
# =============================================================================
def pinball_loss(y_true, y_pred, alpha):
    """Pinball / quantile loss for a single quantile level alpha."""
    err = y_true - y_pred
    return torch.where(err >= 0, alpha * err, (alpha - 1) * err).mean()

def combined_loss(y_true, y_center, y_lower, y_upper, alpha_half=ALPHA_HALF):
    """
    L = pinball(alpha/2, lower) + MAE(center) + pinball(1-alpha/2, upper)
    gamma=1 -> MAE for center (paper finds this best, Table 2)
    """
    loss_center = torch.abs(y_true - y_center).mean()
    loss_lower  = pinball_loss(y_true, y_lower, alpha_half)
    loss_upper  = pinball_loss(y_true, y_upper, 1 - alpha_half)
    return loss_center + loss_lower + loss_upper


# =============================================================================
# STEP 5 — Training function
# =============================================================================
def train_one_model(seed, train_loader, n_countries, epochs=EPOCHS, lr=LR):
    """Train one DeepYC model with a given seed. Returns trained model."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DeepYC(
        n_countries  = n_countries,
        n_maturities = N_MATURITIES,
        lookback     = LOOKBACK,
        q_a          = Q_A,
        q_i          = Q_I,
        dropout      = DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.5)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, label_batch, y_batch in train_loader:
            X_batch     = X_batch.to(DEVICE)
            label_batch = label_batch.to(DEVICE)
            y_batch     = y_batch.to(DEVICE)

            optimizer.zero_grad()
            y_center, y_lower, y_upper = model(X_batch, label_batch)
            loss = combined_loss(y_batch, y_center, y_lower, y_upper)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 50 == 0:
            avg = epoch_loss / len(train_loader)
            print(f"    Epoch {epoch+1:>3}/{epochs}  loss={avg:.5f}")

    return model


# =============================================================================
# STEP 6 — Evaluation on test set
# =============================================================================
def evaluate(models, test_dataset):
    """
    Run all ensemble models on test set.
    Returns DataFrame with columns:
      country, target_date, maturity, actual, fc_center, fc_lower, fc_upper
    """
    all_rows = []

    for model in models:
        model.eval()

    with torch.no_grad():
        for idx in range(len(test_dataset)):
            sample = test_dataset.samples[idx]
            X      = torch.tensor(sample["X"],     dtype=torch.float32).unsqueeze(0).to(DEVICE)
            label  = torch.tensor(sample["label"], dtype=torch.long).unsqueeze(0).to(DEVICE)
            y_raw  = sample["y_raw"]   # un-normalized actual yields (M,)

            # Ensemble: average predictions from all models
            centers, lowers, uppers = [], [], []
            for model in models:
                yc, yl, yu = model(X, label)
                centers.append(denormalize(yc.cpu().numpy()[0]))
                lowers.append(denormalize(yl.cpu().numpy()[0]))
                uppers.append(denormalize(yu.cpu().numpy()[0]))

            fc_center = np.mean(centers, axis=0)
            fc_lower  = np.mean(lowers,  axis=0)
            fc_upper  = np.mean(uppers,  axis=0)

            # Store per-maturity rows
            for m_idx, maturity in enumerate(range(1, 151)):
                all_rows.append({
                    "country"    : sample["country"],
                    "target_date": sample["target_date"],
                    "maturity"   : maturity,
                    "actual"     : y_raw[m_idx],
                    "fc_center"  : fc_center[m_idx],
                    "fc_lower"   : fc_lower[m_idx],
                    "fc_upper"   : fc_upper[m_idx],
                })

    return pd.DataFrame(all_rows)


# =============================================================================
# STEP 7 — Metrics
# =============================================================================
def compute_metrics(df):
    """Compute MSE, MAE, PICP, MPIW from predictions DataFrame."""
    err   = df["actual"] - df["fc_center"]
    cover = (df["actual"] >= df["fc_lower"]) & (df["actual"] <= df["fc_upper"])
    width = df["fc_upper"] - df["fc_lower"]
    return {
        "MSE" : (err**2).mean()    * 1e5,
        "MAE" : err.abs().mean()   * 1e2,
        "PICP": cover.mean(),
        "MPIW": width.mean(),
    }


# =============================================================================
# STEP 8 — MAIN
# =============================================================================
if __name__ == "__main__":

    # ── Train ensemble ────────────────────────────────────────────────────
    print(f"\nTraining {N_ENSEMBLE} ensemble models  ({EPOCHS} epochs each) ...")
    print(f"This will take ~15-30 min on CPU. Go grab a coffee.\n")

    ensemble_models = []
    train_losses    = []

    for run in range(N_ENSEMBLE):
        print(f"\n── Ensemble member {run+1}/{N_ENSEMBLE}  (seed={run}) ──")
        model = train_one_model(
            seed         = run,
            train_loader = train_loader,
            n_countries  = N_COUNTRIES,
            epochs       = EPOCHS,
            lr           = LR,
        )
        ensemble_models.append(model)

        # Save each model checkpoint
        ckpt_path = OUTPUT_DIR / f"deepyc_model_{run}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Saved: {ckpt_path}")

    # ── Evaluate ensemble on test set ─────────────────────────────────────
    print("\nEvaluating ensemble on test set ...")
    pred_df = evaluate(ensemble_models, test_dataset)
    pred_df.to_csv(OUTPUT_DIR / "deepyc_predictions.csv", index=False)
    print(f"Saved predictions: {OUTPUT_DIR}/deepyc_predictions.csv")

    # ── Compute metrics ───────────────────────────────────────────────────
    m = compute_metrics(pred_df)
    print("\n" + "=" * 65)
    print("DeepYC RESULTS  (YC_ATT gamma=1 ensemble, Table 2 paper)")
    print("=" * 65)
    print(f"  MSE  (x1e5): {m['MSE']:.4f}   paper: 0.2887")
    print(f"  MAE  (x1e2): {m['MAE']:.4f}   paper: 0.2616")
    print(f"  PICP       : {m['PICP']:.4f}   paper: 0.9191")
    print(f"  MPIW       : {m['MPIW']:.4f}   paper: 0.0106")

    # Also evaluate each individual model (to show ensemble > individual)
    print("\nIndividual model performance (to show ensemble effect):")
    print(f"{'Run':<6} {'MSE':>8} {'MAE':>8} {'PICP':>8} {'MPIW':>8}")
    print("-" * 40)
    indiv_metrics = []
    for run, model in enumerate(ensemble_models):
        pred_indiv = evaluate([model], test_dataset)
        mi = compute_metrics(pred_indiv)
        indiv_metrics.append(mi)
        print(f"{run:<6} {mi['MSE']:>8.4f} {mi['MAE']:>8.4f} "
              f"{mi['PICP']:>8.4f} {mi['MPIW']:>8.4f}")

    # ── Save metrics ──────────────────────────────────────────────────────
    metrics_df = pd.DataFrame([{"Model":"YC_ATT_ensemble", **m}] +
                               [{"Model":f"YC_ATT_run{i}", **mi}
                                for i, mi in enumerate(indiv_metrics)])
    metrics_df.to_csv(OUTPUT_DIR / "deepyc_metrics.csv", index=False)
    print(f"\nSaved metrics: {OUTPUT_DIR}/deepyc_metrics.csv")

    # ── Plot 1: Forecast vs actual for Euro (Jun 2021) ────────────────────
    print("\nGenerating forecast plots ...")
    euro_jun = pred_df[
        (pred_df["country"] == "Euro") &
        (pred_df["target_date"] == pd.Timestamp("2021-06-30"))
    ].sort_values("maturity")

    if len(euro_jun) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.fill_between(euro_jun["maturity"], euro_jun["fc_lower"],
                        euro_jun["fc_upper"], alpha=0.25, color="steelblue",
                        label="95% PI")
        ax.plot(euro_jun["maturity"], euro_jun["fc_center"],
                color="steelblue", lw=2, label="DeepYC forecast")
        ax.plot(euro_jun["maturity"], euro_jun["actual"],
                color="tomato", lw=2, label="Actual")
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Spot rate")
        ax.set_title("Euro — DeepYC forecast, Jun 2021")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "deepyc_euro_jun2021.png", dpi=150)
        plt.close()
        print(f"  Saved: {OUTPUT_DIR}/deepyc_euro_jun2021.png")

    # ── Plot 2: PICP by country (reproduces Figure 4 style) ───────────────
    country_metrics = []
    for country in countries:
        df_c = pred_df[pred_df["country"] == country]
        if len(df_c) == 0:
            continue
        mc = compute_metrics(df_c)
        country_metrics.append({"country": country, **mc})

    cm_df = pd.DataFrame(country_metrics).sort_values("MSE")
    cm_df.to_csv(OUTPUT_DIR / "deepyc_metrics_by_country.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    for ax, metric, ylabel in zip(axes, ["MSE","MAE","PICP"],
                                  ["MSE (x1e5)","MAE (x1e2)","PICP"]):
        ax.scatter(cm_df["country"], cm_df[metric], color="steelblue", s=40)
        ax.axhline(ALPHA_PI if metric=="PICP" else cm_df[metric].mean(),
                   color="tomato", lw=1.5, ls="--",
                   label="Target 0.95" if metric=="PICP" else "Mean")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("DeepYC — per-country performance metrics", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "deepyc_by_country.png", dpi=150)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/deepyc_by_country.png")

    print("\nPhase 2 complete. Next: run phase3_comparison.py")