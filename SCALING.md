# Linear Scaling Experiments

This folder contains scripts and results for validating the empirical scalability of Hgformer on synthetic bipartite recommendation graphs.

## Synthetic datasets

We generate synthetic user-item bipartite graphs with fixed average degree 20.

```bash
python scripts/scaling/make_synth_recbole.py --name synth_1k --n_users 500 --n_items 500 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_2k --n_users 1000 --n_items 1000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_4k --n_users 2000 --n_items 2000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_8k --n_users 4000 --n_items 4000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_16k --n_users 8000 --n_items 8000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_32k --n_users 16000 --n_items 16000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_64k --n_users 32000 --n_items 32000 --degree 20
python scripts/scaling/make_synth_recbole.py --name synth_128k --n_users 64000 --n_items 64000 --degree 20
```

## Running scaling experiments

```bash
CUDA_VISIBLE_DEVICES=0 python -u run_recbole_gnn.py \
  --config_files baseline_config_fixed/scaling/RecFormer_synth_128k.yaml
```

## Results

The large-regime log-log slopes are:

- Training time: 1.038
- Peak training GPU memory: 0.991

This indicates near-linear empirical training scalability with respect to the number of interactions.
