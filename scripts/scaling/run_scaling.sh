#!/bin/bash
set -e

GPU=${1:-0}

mkdir -p logs/scaling

for DS in synth_1k synth_2k synth_4k synth_8k synth_16k
do
    echo "===== Running $DS on GPU $GPU ====="

    CUDA_VISIBLE_DEVICES=$GPU python -u run_recbole_gnn.py \
        --config_files baseline_config_fixed/scaling/RecFormer_${DS}.yaml \
        2>&1 | tee logs/scaling/${DS}.log

    echo "===== Finished $DS ====="
done
