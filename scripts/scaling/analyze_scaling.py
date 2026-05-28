from pathlib import Path
import re
import csv
import math
import numpy as np
import pandas as pd

log_dir = Path("logs/scaling")
out_dir = Path("logs/scaling")
out_dir.mkdir(parents=True, exist_ok=True)

def parse_scale_name(name):
    # synth_1k -> 1, synth_128k -> 128
    m = re.search(r"synth_(\d+)k", name)
    return int(m.group(1)) if m else 10**18

def mean(xs):
    return sum(xs) / len(xs) if xs else None

rows = []

for log in sorted(log_dir.glob("synth_*.log"), key=lambda p: parse_scale_name(p.stem)):
    text = log.read_text(errors="ignore")
    ds = log.stem

    n_users = None
    n_items = None
    n_inters = None

    m = re.search(r"The number of users:\s+(\d+)", text)
    if m:
        n_users = int(m.group(1))

    m = re.search(r"The number of items:\s+(\d+)", text)
    if m:
        n_items = int(m.group(1))

    m = re.search(r"The number of inters:\s+(\d+)", text)
    if m:
        n_inters = int(m.group(1))

    # epoch training time
    epoch_time_pairs = re.findall(
        r"epoch\s+(\d+)\s+training\s+\[time:\s*([0-9.]+)s",
        text
    )
    all_times = [(int(e), float(t)) for e, t in epoch_time_pairs]

    # 排除 epoch 0 warmup
    non_warmup_times = [t for e, t in all_times if e > 0]

    # Train lines GPU RAM
    train_mems = [
        float(x)
        for x in re.findall(r"Train\s+\d+:.*?GPU RAM:\s*([0-9.]+)\s*G/", text)
    ]

    # Evaluation lines GPU RAM
    eval_mems = [
        float(x)
        for x in re.findall(r"Evaluate\s+:.*?GPU RAM:\s*([0-9.]+)\s*G/", text)
    ]

    # valid/test metrics, optional
    test_match = re.search(r"test result: OrderedDict\((.*?)\)\]", text, re.S)
    finished = "test result:" in text or "Finished training" in text

    rows.append({
        "dataset": ds,
        "scale_k": parse_scale_name(ds),
        "users": n_users,
        "items": n_items,
        "N_users_plus_items": None if n_users is None or n_items is None else n_users + n_items,
        "E_interactions": n_inters,
        "epochs_parsed": len(all_times),
        "mean_train_time_all_sec": mean([t for _, t in all_times]),
        "mean_train_time_excl_epoch0_sec": mean(non_warmup_times),
        "epoch0_time_sec": all_times[0][1] if all_times else None,
        "peak_train_gpu_mem_GB": max(train_mems) if train_mems else None,
        "peak_eval_gpu_mem_GB": max(eval_mems) if eval_mems else None,
        "peak_total_gpu_mem_GB": max(train_mems + eval_mems) if (train_mems or eval_mems) else None,
        "finished": finished,
    })

df = pd.DataFrame(rows)
df = df.sort_values("scale_k")

summary_csv = out_dir / "scaling_summary.csv"
df.to_csv(summary_csv, index=False)

print("\n=== Scaling Summary ===")
print(df[[
    "dataset",
    "N_users_plus_items",
    "E_interactions",
    "epochs_parsed",
    "mean_train_time_excl_epoch0_sec",
    "peak_train_gpu_mem_GB",
    "peak_eval_gpu_mem_GB",
    "peak_total_gpu_mem_GB",
    "finished",
]].to_string(index=False))

def fit_slope(df_sub, x_col, y_col):
    d = df_sub[[x_col, y_col]].dropna()
    d = d[(d[x_col] > 0) & (d[y_col] > 0)]
    if len(d) < 2:
        return None
    x = d[x_col].to_numpy(dtype=float)
    y = d[y_col].to_numpy(dtype=float)
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return slope

metrics = [
    "mean_train_time_excl_epoch0_sec",
    "peak_train_gpu_mem_GB",
    "peak_eval_gpu_mem_GB",
    "peak_total_gpu_mem_GB",
]

print("\n=== Log-log slopes versus E_interactions: all scales ===")
for y in metrics:
    slope = fit_slope(df, "E_interactions", y)
    print(f"{y}: slope = {slope:.3f}" if slope is not None else f"{y}: not enough data")

# 大规模区间：从 synth_16k 开始
df_large = df[df["scale_k"] >= 16]

print("\n=== Log-log slopes versus E_interactions: large regime, scale >= 16k ===")
for y in metrics:
    slope = fit_slope(df_large, "E_interactions", y)
    print(f"{y}: slope = {slope:.3f}" if slope is not None else f"{y}: not enough data")

# 相邻规模倍率
ratio_rows = []
df2 = df.dropna(subset=["E_interactions"]).sort_values("E_interactions").reset_index(drop=True)

for i in range(1, len(df2)):
    prev = df2.iloc[i - 1]
    cur = df2.iloc[i]

    row = {
        "from": prev["dataset"],
        "to": cur["dataset"],
        "E_ratio": cur["E_interactions"] / prev["E_interactions"],
    }

    for y in metrics:
        if pd.notna(prev[y]) and pd.notna(cur[y]) and prev[y] > 0:
            row[f"{y}_ratio"] = cur[y] / prev[y]
        else:
            row[f"{y}_ratio"] = None

    ratio_rows.append(row)

ratio_df = pd.DataFrame(ratio_rows)
ratio_csv = out_dir / "scaling_ratios.csv"
ratio_df.to_csv(ratio_csv, index=False)

print("\n=== Adjacent scale ratios ===")
print(ratio_df.to_string(index=False))

# Markdown table
md_path = out_dir / "scaling_summary.md"
with md_path.open("w") as f:
    f.write("# Scaling Summary\n\n")
    f.write(df[[
        "dataset",
        "N_users_plus_items",
        "E_interactions",
        "mean_train_time_excl_epoch0_sec",
        "peak_train_gpu_mem_GB",
        "peak_eval_gpu_mem_GB",
        "peak_total_gpu_mem_GB",
    ]].to_markdown(index=False))
    f.write("\n\n# Adjacent Ratios\n\n")
    f.write(ratio_df.to_markdown(index=False))
    f.write("\n")

print(f"\nwrote {summary_csv}")
print(f"wrote {ratio_csv}")
print(f"wrote {md_path}")
