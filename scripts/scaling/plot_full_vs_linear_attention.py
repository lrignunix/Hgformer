from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

csv_path = Path("results/scaling/full_vs_linear_attention.csv")
out_dir = Path("figures/scaling")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)
df_ok = df[df["status"] == "ok"].copy()

KLEIN_BLUE = "#002FA7"
BURNT_ORANGE = "#C96A3D"
SOFT_GRAY = "#7F7F7F"
DARK_TEXT = "#1F1F1F"
LIGHT_GRID = "#D9D9D9"

colors = {
    "linear": KLEIN_BLUE,
    "full": BURNT_ORANGE,
}

labels = {
    "linear": "Linearized attention",
    "full": "Full attention",
}

# Memory plot: most reliable and most important
plt.figure(figsize=(8.2, 5.8))

for mode in ["linear", "full"]:
    sub = df_ok[df_ok["mode"] == mode].sort_values("N")
    plt.loglog(
        sub["N"],
        sub["peak_mem_GB"],
        marker="o",
        linewidth=2.6,
        markersize=7,
        color=colors[mode],
        label=labels[mode],
    )

# Mark OOM points for full attention
df_oom = df[(df["mode"] == "full") & (df["status"] != "ok")].sort_values("N")
if len(df_oom) > 0:
    # Put OOM markers slightly above last successful full-attention memory
    full_ok = df_ok[df_ok["mode"] == "full"].sort_values("N")
    if len(full_ok) > 0:
        y_oom = full_ok["peak_mem_GB"].max() * 1.25
    else:
        y_oom = 1.0

    plt.scatter(
        df_oom["N"],
        [y_oom] * len(df_oom),
        marker="x",
        s=90,
        color=SOFT_GRAY,
        label="Full attention OOM",
    )

plt.xlabel("Number of users/items $N=M$", fontsize=12, color=DARK_TEXT)
plt.ylabel("Peak GPU memory (GB)", fontsize=12, color=DARK_TEXT)
plt.title("Full Attention vs Linearized Attention", fontsize=14, color=DARK_TEXT, pad=12)
plt.grid(True, which="both", linestyle="--", linewidth=0.7, color=LIGHT_GRID, alpha=0.95)
plt.legend(frameon=False, fontsize=10, loc="upper left")
plt.tight_layout()

mem_png = out_dir / "full_vs_linear_memory.png"
mem_pdf = out_dir / "full_vs_linear_memory.pdf"
plt.savefig(mem_png, dpi=300, bbox_inches="tight")
plt.savefig(mem_pdf, bbox_inches="tight")
plt.close()

print(f"Saved {mem_png}")
print(f"Saved {mem_pdf}")

# Time plot: useful but noisier
plt.figure(figsize=(8.2, 5.8))

for mode in ["linear", "full"]:
    sub = df_ok[df_ok["mode"] == mode].sort_values("N")
    plt.loglog(
        sub["N"],
        sub["time_sec"],
        marker="o",
        linewidth=2.6,
        markersize=7,
        color=colors[mode],
        label=labels[mode],
    )

plt.xlabel("Number of users/items $N=M$", fontsize=12, color=DARK_TEXT)
plt.ylabel("Forward-backward time (s)", fontsize=12, color=DARK_TEXT)
plt.title("Attention Runtime Comparison", fontsize=14, color=DARK_TEXT, pad=12)
plt.grid(True, which="both", linestyle="--", linewidth=0.7, color=LIGHT_GRID, alpha=0.95)
plt.legend(frameon=False, fontsize=10, loc="upper left")
plt.tight_layout()

time_png = out_dir / "full_vs_linear_time.png"
time_pdf = out_dir / "full_vs_linear_time.pdf"
plt.savefig(time_png, dpi=300, bbox_inches="tight")
plt.savefig(time_pdf, bbox_inches="tight")
plt.close()

print(f"Saved {time_png}")
print(f"Saved {time_pdf}")
