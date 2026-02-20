# =============================================================================
# phase3_comparison.py
#
# Generates all publication-quality figures and the final comparison table
# for the project report. No new model training — reads saved predictions.
#
# INPUTS (must exist):
#   results/phase1/benchmark_metrics.csv
#   results/phase1/betas_nss.csv
#   results/phase2/deepyc_predictions.csv          (M=150)
#   results/phase2_m30/deepyc_m30_predictions.csv  (M=30)
#   data/processed/eiopa_panel.csv
#
# OUTPUTS:
#   results/phase3/fig1_combined_metrics_table.csv  <- Table for report
#   results/phase3/fig2_model_comparison_bar.png    <- Bar chart all metrics
#   results/phase3/fig3_euro_forecasts_grid.png     <- All 12 test months Euro
#   results/phase3/fig4_picp_by_country.png         <- PICP scatter vs NSS_VAR
#   results/phase3/fig5_ensemble_boxplot.png        <- Ensemble variance plot
#   results/phase3/fig6_em_vs_developed.png         <- EM vs developed analysis
# =============================================================================

import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

OUTPUT_DIR = Path("results/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
C_NS     = "#4C72B0"   # blue  — Nelson-Siegel family
C_DEEPYC = "#DD8452"   # orange — DeepYC M=150
C_M30    = "#55A868"   # green  — DeepYC M=30
C_ACTUAL = "#C44E52"   # red    — actual data
C_PAPER  = "#8172B2"   # purple — paper reference

# =============================================================================
# Load all results
# =============================================================================
print("Loading results ...")

# Phase 1 — benchmark metrics
bench_df = pd.read_csv("results/phase1/benchmark_metrics.csv")
bench_dict = {row["Model"]: row.to_dict() for _, row in bench_df.iterrows()}

# Phase 2 — DeepYC M=150 predictions & per-run metrics
pred_150 = pd.read_csv("results/phase2/deepyc_predictions.csv",
                        parse_dates=["target_date"])
metrics_150_df = pd.read_csv("results/phase2/deepyc_metrics.csv")
metrics_150 = metrics_150_df[metrics_150_df["Model"]=="YC_ATT_ensemble"].iloc[0].to_dict()
runs_150    = metrics_150_df[metrics_150_df["Model"].str.startswith("YC_ATT_run")]

# Phase 2 M=30 — DeepYC M=30 predictions
pred_30 = pd.read_csv("results/phase2_m30/deepyc_m30_predictions.csv",
                       parse_dates=["target_date"])
metrics_30_df = pd.read_csv("results/phase2_m30/deepyc_m30_metrics.csv")
metrics_30 = metrics_30_df[metrics_30_df["Model"]=="Ensemble_M30"].iloc[0].to_dict()
runs_30    = metrics_30_df[metrics_30_df["Model"].str.startswith("Run_")]

# Raw panel (for NSS_VAR reconstructed forecasts proxy)
panel = pd.read_csv("data/processed/eiopa_panel.csv", parse_dates=["date"])

# Paper reference values
paper = {"MSE": 0.2887, "MAE": 0.2616, "PICP": 0.9191, "MPIW": 0.0106}

def compute_metrics(df, lo="fc_lower", hi="fc_upper"):
    err   = df["actual"] - df["fc_center"]
    cover = (df["actual"] >= df[lo]) & (df["actual"] <= df[hi])
    return {
        "MSE" : (err**2).mean()  * 1e5,
        "MAE" : err.abs().mean() * 1e2,
        "PICP": cover.mean(),
        "MPIW": (df[hi] - df[lo]).mean(),
    }

print("  All files loaded successfully")

# =============================================================================
# Figure 1 — Combined metrics table (save as CSV for LaTeX/report)
# =============================================================================
print("\nBuilding combined metrics table ...")

rows = []
# Benchmarks (Phase 1)
model_labels = {
    "NS_AR"  : "NS AR",
    "NS_VAR" : "NS VAR",
    "NSS_AR" : "NSS AR",
    "NSS_VAR": "NSS VAR (best benchmark)",
}
for key, label in model_labels.items():
    r = bench_dict.get(key, {})
    rows.append({
        "Model": label, "Type": "Benchmark",
        "MSE":  round(r.get("MSE", np.nan), 4),
        "MAE":  round(r.get("MAE", np.nan), 4),
        "PICP": round(r.get("PICP", np.nan), 4),
        "MPIW": round(r.get("MPIW", np.nan), 4),
    })

# DeepYC results (Phase 2)
rows.append({
    "Model": "YC_ATT ensemble (M=150)", "Type": "DeepYC",
    "MSE":  round(metrics_150["MSE"],  4),
    "MAE":  round(metrics_150["MAE"],  4),
    "PICP": round(metrics_150["PICP"], 4),
    "MPIW": round(metrics_150["MPIW"], 4),
})
rows.append({
    "Model": "YC_ATT ensemble (M=30)", "Type": "DeepYC",
    "MSE":  round(metrics_30["MSE"],  4),
    "MAE":  round(metrics_30["MAE"],  4),
    "PICP": round(metrics_30["PICP"], 4),
    "MPIW": round(metrics_30["MPIW"], 4),
})

# Paper reference
rows.append({
    "Model": "YC_ATT ensemble (paper)", "Type": "Paper reference",
    "MSE":  paper["MSE"], "MAE":  paper["MAE"],
    "PICP": paper["PICP"], "MPIW": paper["MPIW"],
})

table_df = pd.DataFrame(rows)
table_df.to_csv(OUTPUT_DIR / "fig1_combined_metrics_table.csv", index=False)

print("\n" + "="*72)
print("COMBINED RESULTS TABLE")
print("="*72)
print(f"{'Model':<32} {'MSE':>8} {'MAE':>8} {'PICP':>8} {'MPIW':>10}")
print("-"*70)
for _, r in table_df.iterrows():
    marker = " *" if "best benchmark" in r["Model"] else ""
    marker = " **" if "paper" in r["Model"] else marker
    print(f"{r['Model']:<32} {r['MSE']:>8.4f} {r['MAE']:>8.4f} "
          f"{r['PICP']:>8.4f} {r['MPIW']:>10.4f}{marker}")
print("* best benchmark   ** paper reference values")

# =============================================================================
# Figure 2 — Bar chart: all models across all 4 metrics
# =============================================================================
print("\nFigure 2: model comparison bar chart ...")

metrics_list = ["MSE", "MAE", "PICP", "MPIW"]
metric_labels = ["MSE (×10⁵)", "MAE (×10²)", "PICP", "MPIW"]
model_names = [r["Model"] for r in rows]
colors = [C_NS]*4 + [C_DEEPYC, C_M30, C_PAPER]

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, metric, mlabel in zip(axes, metrics_list, metric_labels):
    values = [r[metric] for r in rows]
    # Cap NSS_AR MPIW for readability
    if metric == "MPIW":
        values_plot = [min(v, 0.05) for v in values]
    else:
        values_plot = values

    bars = ax.bar(range(len(model_names)), values_plot, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.8)

    # Highlight paper target
    if metric == "PICP":
        ax.axhline(0.95, color="tomato", lw=1.5, ls="--", alpha=0.7,
                   label="Target 0.95")
        ax.legend(fontsize=7)

    ax.set_ylabel(mlabel, fontsize=10)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(
        ["NS\nAR", "NS\nVAR", "NSS\nAR", "NSS\nVAR",
         "DeepYC\nM=150", "DeepYC\nM=30", "Paper\nref."],
        fontsize=8
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

legend_elements = [
    Line2D([0],[0], color=C_NS,     lw=6, label="Benchmark (NS family)"),
    Line2D([0],[0], color=C_DEEPYC, lw=6, label="DeepYC M=150"),
    Line2D([0],[0], color=C_M30,    lw=6, label="DeepYC M=30"),
    Line2D([0],[0], color=C_PAPER,  lw=6, label="Paper reference"),
]
fig.legend(handles=legend_elements, loc="upper center", ncol=4,
           fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Model comparison: all metrics (our replication vs paper)",
             fontsize=11, fontweight="bold", y=1.06)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2_model_comparison_bar.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("  Saved: fig2_model_comparison_bar.png")

# =============================================================================
# Figure 3 — Euro: all 12 test months, DeepYC M=150 vs M=30
# =============================================================================
print("Figure 3: Euro forecast grid ...")

euro_150 = pred_150[pred_150["country"] == "Euro"].sort_values(["target_date","maturity"])
euro_30  = pred_30[pred_30["country"]   == "Euro"].sort_values(["target_date","maturity"])

test_months = sorted(euro_150["target_date"].unique())

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, tdate in zip(axes.flatten(), test_months):
    e150 = euro_150[euro_150["target_date"]==tdate].sort_values("maturity")
    e30  = euro_30[euro_30["target_date"]==tdate].sort_values("maturity")

    # M=150 full range
    ax.fill_between(e150["maturity"], e150["fc_lower"], e150["fc_upper"],
                    alpha=0.15, color=C_DEEPYC)
    ax.plot(e150["maturity"], e150["fc_center"],
            color=C_DEEPYC, lw=1.5, label="DeepYC M=150")

    # M=30 overlay (only up to maturity 30)
    ax.fill_between(e30["maturity"], e30["fc_lower"], e30["fc_upper"],
                    alpha=0.2, color=C_M30)
    ax.plot(e30["maturity"], e30["fc_center"],
            color=C_M30, lw=1.5, label="DeepYC M=30")

    # Actual (from M=150 predictions which cover full range)
    ax.plot(e150["maturity"], e150["actual"],
            color=C_ACTUAL, lw=1.5, label="Actual")

    ax.set_title(pd.Timestamp(tdate).strftime("%b %Y"), fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)

# Shared legend
handles = [
    Line2D([0],[0], color=C_DEEPYC, lw=2, label="DeepYC M=150"),
    Line2D([0],[0], color=C_M30,    lw=2, label="DeepYC M=30"),
    Line2D([0],[0], color=C_ACTUAL, lw=2, label="Actual"),
]
fig.legend(handles=handles, loc="lower center", ncol=3,
           fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Euro yield curve — DeepYC forecasts, all 12 test months (2021)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_euro_forecasts_grid.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("  Saved: fig3_euro_forecasts_grid.png")

# =============================================================================
# Figure 4 — Per-country PICP: DeepYC M=150 vs NSS_VAR proxy
#             (NSS_VAR PICP read from Phase 1 by-country if available,
#              otherwise use global NSS_VAR PICP as reference line)
# =============================================================================
print("Figure 4: PICP by country ...")

countries = sorted(pred_150["country"].unique())
c_picp_150, c_picp_30, c_mse_150 = [], [], []

for c in countries:
    d150 = pred_150[pred_150["country"]==c]
    d30  = pred_30[pred_30["country"]==c]
    if len(d150):
        m = compute_metrics(d150)
        c_picp_150.append({"country": c, "PICP": m["PICP"], "MSE": m["MSE"]})
    if len(d30):
        m = compute_metrics(d30)
        c_picp_30.append({"country": c, "PICP": m["PICP"]})

df_p150 = pd.DataFrame(c_picp_150).sort_values("country")
df_p30  = pd.DataFrame(c_picp_30).sort_values("country")

# Classify countries
em_countries = {"Turkey","Brazil","Mexico","India","China","South Africa",
                "Colombia","Malaysia","Russia","Thailand","Chile"}

df_p150["type"] = df_p150["country"].apply(
    lambda c: "Emerging" if c in em_countries else "Developed")

fig, axes = plt.subplots(2, 1, figsize=(16, 9))

# Top: PICP comparison
ax = axes[0]
x = np.arange(len(df_p150))
ax.scatter(x, df_p150["PICP"], color=[
    "#e07b54" if t=="Emerging" else C_DEEPYC
    for t in df_p150["type"]], s=50, zorder=3, label="DeepYC M=150")
ax.scatter(x, df_p30["PICP"].values, color=[
    "#78c278" if t=="Emerging" else C_M30
    for t in df_p150["type"]], s=50, marker="^", zorder=3, label="DeepYC M=30")
ax.axhline(0.95, color="tomato", lw=1.5, ls="--", label="Target 0.95")
ax.axhline(bench_dict["NSS_VAR"]["PICP"], color=C_NS, lw=1.5, ls=":",
           label=f"NSS_VAR global ({bench_dict['NSS_VAR']['PICP']:.3f})")
ax.set_xticks(x)
ax.set_xticklabels(df_p150["country"], rotation=90, fontsize=7)
ax.set_ylabel("PICP", fontsize=10)
ax.set_ylim(-0.02, 1.08)
ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=4)
ax.set_title("Prediction interval coverage by country", fontsize=11)

# Add EM country labels
for i, row in df_p150.iterrows():
    idx = df_p150.index.get_loc(i)
    if row["country"] in em_countries:
        ax.annotate(row["country"], (idx, row["PICP"]),
                    textcoords="offset points", xytext=(0, 6),
                    fontsize=5.5, color="#e07b54", ha="center")

# Bottom: MSE by country sorted
ax2 = axes[1]
df_mse = df_p150.sort_values("MSE")
bar_colors = ["#e07b54" if t=="Emerging" else C_DEEPYC
              for t in df_mse["type"]]
ax2.bar(range(len(df_mse)), np.minimum(df_mse["MSE"], 10), color=bar_colors,
        alpha=0.8, edgecolor="white")
ax2.set_xticks(range(len(df_mse)))
ax2.set_xticklabels(df_mse["country"], rotation=90, fontsize=7)
ax2.set_ylabel("MSE (×10⁵, capped at 10)", fontsize=10)
ax2.axhline(bench_dict["NSS_VAR"]["MSE"], color=C_NS, lw=1.5, ls=":",
            label=f"NSS_VAR global ({bench_dict['NSS_VAR']['MSE']:.3f})")
ax2.grid(axis="y", alpha=0.3); ax2.set_axisbelow(True)
ax2.legend(fontsize=8)
ax2.set_title("MSE by country (DeepYC M=150, sorted ascending)", fontsize=11)

legend_em = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor="#e07b54",
           markersize=8, label="Emerging market"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor=C_DEEPYC,
           markersize=8, label="Developed"),
]
fig.legend(handles=legend_em, loc="upper right", fontsize=8)
fig.suptitle("DeepYC performance by country", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig4_picp_by_country.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: fig4_picp_by_country.png")

# =============================================================================
# Figure 5 — Ensemble variance: individual runs vs ensemble
# =============================================================================
print("Figure 5: ensemble boxplot ...")

metrics_all = {
    "MSE" : {"M=150": runs_150["MSE"].values,  "M=30": runs_30["MSE"].values},
    "MAE" : {"M=150": runs_150["MAE"].values,  "M=30": runs_30["MAE"].values},
    "PICP": {"M=150": runs_150["PICP"].values, "M=30": runs_30["PICP"].values},
    "MPIW": {"M=150": runs_150["MPIW"].values, "M=30": runs_30["MPIW"].values},
}

fig, axes = plt.subplots(1, 4, figsize=(14, 5))
for ax, (metric, data) in zip(axes, metrics_all.items()):
    bp = ax.boxplot(
        [data["M=150"], data["M=30"]],
        labels=["M=150", "M=30"],
        patch_artist=True,
        medianprops=dict(color="black", lw=2),
    )
    bp["boxes"][0].set_facecolor(C_DEEPYC); bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(C_M30);    bp["boxes"][1].set_alpha(0.7)

    # Mark ensemble value
    ax.scatter([1], [metrics_150[metric]], color=C_DEEPYC, s=80,
               zorder=5, marker="D", label="Ensemble M=150")
    ax.scatter([2], [metrics_30[metric]],  color=C_M30,    s=80,
               zorder=5, marker="D", label="Ensemble M=30")

    if metric == "PICP":
        ax.axhline(0.95, color="tomato", lw=1.2, ls="--", alpha=0.7)
    ax.set_title(metric, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

axes[0].legend(fontsize=7)
fig.suptitle("Ensemble variance across 10 training runs\n"
             "◆ = ensemble average (averaging 10 models reduces variance)",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig5_ensemble_boxplot.png", dpi=150)
plt.close()
print("  Saved: fig5_ensemble_boxplot.png")

# =============================================================================
# Figure 6 — Emerging vs Developed: DeepYC performance gap
# =============================================================================
print("Figure 6: EM vs developed analysis ...")

df_p150["MSE_log"] = np.log10(df_p150["MSE"].clip(lower=1e-6))

em_mask = df_p150["type"] == "Emerging"
dev_mask = ~em_mask

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# 6a: MSE distribution
ax = axes[0]
em_mse  = df_p150[em_mask]["MSE"].values
dev_mse = df_p150[dev_mask]["MSE"].values
bp = ax.boxplot([dev_mse, em_mse], labels=["Developed", "Emerging"],
                patch_artist=True,
                medianprops=dict(color="black", lw=2))
bp["boxes"][0].set_facecolor("#AEC6E8")
bp["boxes"][1].set_facecolor("#FFAA88")
ax.set_ylabel("MSE (×10⁵)"); ax.set_title("MSE distribution")
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

# 6b: PICP distribution
ax = axes[1]
em_picp  = df_p150[em_mask]["PICP"].values
dev_picp = df_p150[dev_mask]["PICP"].values
bp = ax.boxplot([dev_picp, em_picp], labels=["Developed", "Emerging"],
                patch_artist=True,
                medianprops=dict(color="black", lw=2))
bp["boxes"][0].set_facecolor("#AEC6E8")
bp["boxes"][1].set_facecolor("#FFAA88")
ax.axhline(0.95, color="tomato", lw=1.2, ls="--", alpha=0.7, label="Target 0.95")
ax.set_ylabel("PICP"); ax.set_title("PICP distribution"); ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

# 6c: Scatter MSE vs PICP labelling top countries
ax = axes[2]
for _, row in df_p150.iterrows():
    color = "#e07b54" if row["type"]=="Emerging" else C_DEEPYC
    ax.scatter(row["MSE"], row["PICP"], color=color, s=40, alpha=0.8)
    if row["MSE"] > 3 or row["PICP"] > 0.95 or row["country"] in em_countries:
        ax.annotate(row["country"], (row["MSE"], row["PICP"]),
                    textcoords="offset points", xytext=(4, 2), fontsize=6)
ax.axhline(0.95, color="tomato", lw=1, ls="--", alpha=0.7)
ax.set_xlabel("MSE (×10⁵)"); ax.set_ylabel("PICP")
ax.set_title("MSE vs PICP by country")
legend_elements2 = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor="#e07b54",
           markersize=8, label="Emerging"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor=C_DEEPYC,
           markersize=8, label="Developed"),
]
ax.legend(handles=legend_elements2, fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle("Emerging vs developed markets — DeepYC M=150 performance",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig6_em_vs_developed.png", dpi=150)
plt.close()
print("  Saved: fig6_em_vs_developed.png")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "="*65)
print("PHASE 3 COMPLETE — files saved to results/phase3/")
print("="*65)
print("  fig1_combined_metrics_table.csv  <- paste into report Table")
print("  fig2_model_comparison_bar.png    <- Results section overview")
print("  fig3_euro_forecasts_grid.png     <- Figure 3 style (12 months)")
print("  fig4_picp_by_country.png         <- Country-level analysis")
print("  fig5_ensemble_boxplot.png        <- Ensemble effect")
print("  fig6_em_vs_developed.png         <- EM vs developed insight")
print()
print("Next step: write the report using phase4_report_outline.md")