from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

csv_path = Path("results/scaling/scaling_summary.csv")
out_dir = Path("figures/scaling")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path).sort_values("E_interactions")

x = df["E_interactions"].to_numpy(dtype=float)
time = df["mean_train_time_excl_epoch0_sec"].to_numpy(dtype=float)
mem = df["peak_train_gpu_mem_GB"].to_numpy(dtype=float)

x_norm = x / x[0]
time_norm = time / time[0]
mem_norm = mem / mem[0]

large_mask = df["scale_k"].to_numpy(dtype=float) >= 16

def fit_slope(xv, yv):
    mask = (xv > 0) & (yv > 0)
    slope, intercept = np.polyfit(np.log(xv[mask]), np.log(yv[mask]), 1)
    return slope, intercept

time_slope, _ = fit_slope(x[large_mask], time[large_mask])
mem_slope, _ = fit_slope(x[large_mask], mem[large_mask])

KLEIN_BLUE = "#002FA7"
BURNT_ORANGE = "#C96A3D"
SOFT_GRAY = "#7F7F7F"
DARK_TEXT = "#1F1F1F"
LIGHT_GRID = "#D9D9D9"

fig_path_png = out_dir / "empirical_scaling_linearized_hgformer.png"
fig_path_pdf = out_dir / "empirical_scaling_linearized_hgformer.pdf"

plt.figure(figsize=(8.2, 5.8))

plt.loglog(
    x,
    time_norm,
    marker="o",
    markersize=7,
    linewidth=2.6,
    color=KLEIN_BLUE,
    label=f"Time, large-regime slope = {time_slope:.3f}",
)

plt.loglog(
    x,
    mem_norm,
    marker="s",
    markersize=7,
    linewidth=2.6,
    color=BURNT_ORANGE,
    label=f"Memory, large-regime slope = {mem_slope:.3f}",
)

plt.loglog(
    x,
    x_norm,
    linestyle="--",
    linewidth=2.0,
    color=SOFT_GRAY,
    label="Ideal linear scaling",
)

plt.xlabel("Number of interactions $E$", fontsize=12, color=DARK_TEXT)
plt.ylabel("Normalized time / memory relative to $E=10^4$", fontsize=12, color=DARK_TEXT)
plt.title("Empirical Scaling of Linearized Hgformer", fontsize=14, color=DARK_TEXT, pad=12)

plt.grid(True, which="both", linestyle="--", linewidth=0.7, color=LIGHT_GRID, alpha=0.95)
plt.legend(frameon=False, fontsize=10, loc="upper left")
plt.tight_layout()

plt.savefig(fig_path_png, dpi=300, bbox_inches="tight")
plt.savefig(fig_path_pdf, bbox_inches="tight")

print(f"Saved {fig_path_png}")
print(f"Saved {fig_path_pdf}")
print(f"Time large-regime slope = {time_slope:.3f}")
print(f"Memory large-regime slope = {mem_slope:.3f}")
