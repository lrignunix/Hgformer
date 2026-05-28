from pathlib import Path
import yaml

base = Path("baseline_config_fixed/RecFormer_ml100k_test.yaml")
out_dir = Path("baseline_config_fixed/scaling")
out_dir.mkdir(parents=True, exist_ok=True)

with base.open() as f:
    cfg = yaml.safe_load(f)

datasets = ["synth_1k", "synth_2k", "synth_4k", "synth_8k", "synth_16k"]

for ds in datasets:
    c = dict(cfg)
    c["dataset"] = ds
    c["data_path"] = "dataset"

    # 复杂度实验只关心单 epoch 时间/显存，先减少训练轮数
    c["epochs"] = 3
    c["eval_step"] = 1000
    c["stopping_step"] = 1000
    c["train_batch_size"] = 32768
    c["eval_batch_size"] = 40960000
    c["numerical_features"] = []

    out = out_dir / f"RecFormer_{ds}.yaml"
    with out.open("w") as f:
        yaml.safe_dump(c, f, sort_keys=False)

    print("wrote", out)
