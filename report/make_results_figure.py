"""Draws report/figures/results_overview.png. Run from the repository root:  python report/make_results_figure.py"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "preprocessed_multiyear_outputs"
out = sys.argv[2] if len(sys.argv) > 2 else "report/figures/results_overview.png"
res = pd.read_csv(f"{D}/model_results.csv"); ci = pd.read_csv(f"{D}/model_bootstrap_ci.csv")
BASE = "normal level x current deviation"          # the strongest baseline; the bootstrap table is paired against it
rows = [  # (label, name in results, colour)
 ("LightGBM", "LightGBM (leaves=255)", "#1f4e9a"), ("HistGradientBoosting", "HistGradientBoosting (leaves=127)", "#3a75c4"),
 ("XGBoost", "XGBoost (depth=8)", "#6b9bd8"), ("Random Forest (84 MB)", "Random Forest (depth=None, leaf=20; best under 95 MB, shipped)", "#2e8b57"),
 ("Decision Tree", "Decision Tree (depth=12, leaf=20)", "#e08a1e"), ("Linear regression (no PCA)", "Linear Regression, no PCA [reference]", "#9b72c9"),
 ("PCA + linear regression", "PCA (n=43) + LinearRegression", "#7d4fb0"),
 ("Baseline: usual level x current deviation", BASE, "#6f6f6f"), ("Baseline: historical average", "historical avg (train weekday-hour median)", "#9a9a9a"),
 ("Baseline: same hour last week", "same hour last week", "#b5b5b5"), ("Baseline: persistence", "persistence (y=lag_0)", "#cfcfcf")]
get = lambda n, s: float(res[(res.model == n) & (res.set == s)]["MAE"].iloc[0])
fig, ax = plt.subplots(figsize=(10, 5.2))
y = np.arange(len(rows))[::-1]
for yi, (lab, n, col) in zip(y, rows):
    t = get(n, "test")
    c = ci[(ci.set == "test") & (ci.reference == BASE) & (ci.model == n)]
    err = None if c.empty else [[t - c.MAE_ci_low.iloc[0]], [c.MAE_ci_high.iloc[0] - t]]
    ax.barh(yi, t, color=col, height=0.62, xerr=err, error_kw=dict(ecolor="#333", capsize=3, lw=1))
    v, h = get(n, "val"), get(n, "test_holdout_sensors")
    right = max(t + (0 if err is None else err[1][0]), v, h)
    ax.text(right + 9, yi, f"{t:.1f}", va="center", fontsize=9, fontweight="bold" if t < 125 else "normal")
    ax.plot(v, yi + 0.2, "o", ms=5, mfc="white", mec="#222", zorder=3)
    ax.plot(h, yi - 0.2, "D", ms=4.5, color="#c0392b", zorder=3)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
ax.axhline(y[6] - 0.5, color="#888", lw=0.8, ls=":")
ax.set_xlabel("MAE (vehicles per hour, lower is better)")
ax.set_xlim(0, 560); ax.grid(axis="x", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1f4e9a", label="Test 2019, 100 sensors (95% CI)"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec="#222", label="Validation, Jul–Dec 2018"),
                   Line2D([], [], marker="D", ls="", color="#c0392b", label="Unseen sensors, 2019")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5, frameon=False)
plt.tight_layout(); plt.savefig(out, dpi=200); print("saved", out)
