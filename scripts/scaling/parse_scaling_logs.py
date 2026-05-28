from pathlib import Path
import re
import csv

log_dir = Path("logs/scaling")
rows = []

def mean(xs):
    return sum(xs) / len(xs) if xs else None

for log in sorted(log_dir.glob("synth_*.log")):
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

    # exclude epoch 0 warmup
    non_warmup_times = [t for e, t in all_times if e > 0]

    # training GPU RAM lines
    train_mems = [
        float(x)
        for x in re.findall(r"Train\s+\d+:.*?GPU RAM:\s*([0-9.]+)\s*G/", text)
    ]

    # evaluation GPU RAM lines
    eval_mems = [
        float(x)
        for x in re.findall(r"Evaluate\s+:.*?GPU RAM:\s*([0-9.]+)\s*G/", text)
    ]

    rows.append({
        "dataset": ds,
        "users": n_users,
        "items": n_items,
        "N=users+items": None if n_users is None or n_items is None else n_users + n_items,
        "E=interactions": n_inters,
        "epochs_parsed": len(all_times),
        "mean_train_time_all_sec": mean([t for _, t in all_times]),
        "mean_train_time_excl_epoch0_sec": mean(non_warmup_times),
        "peak_train_gpu_mem_GB": max(train_mems) if train_mems else None,
        "peak_eval_gpu_mem_GB": max(eval_mems) if eval_mems else None,
        "peak_total_gpu_mem_GB": max(train_mems + eval_mems) if (train_mems or eval_mems) else None,
    })

out = Path("logs/scaling/scaling_summary.csv")
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("wrote", out)
for r in rows:
    print(r)

