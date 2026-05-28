import pandas as pd
import numpy as np

df = pd.read_csv("logs/scaling/scaling_summary.csv")
df = df.dropna()

print(df)

for y in [
    "mean_train_time_excl_epoch0_sec",
    "peak_train_gpu_mem_GB",
    "peak_total_gpu_mem_GB",
]:
    x = df["E=interactions"].to_numpy(dtype=float)
    v = df[y].to_numpy(dtype=float)

    mask = (x > 0) & (v > 0)
    slope, intercept = np.polyfit(np.log(x[mask]), np.log(v[mask]), 1)

    print(f"{y}: log-log slope vs E = {slope:.3f}")
