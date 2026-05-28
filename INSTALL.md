# Installation

This repository was tested with Python 3.10, PyTorch 2.5.1 + CUDA 12.1.

```bash
conda create -n hgformer python=3.10 -y
conda activate hgformer

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

pip install geoopt einops numpy scipy pandas scikit-learn pyyaml tqdm tensorboard colorlog tabulate matplotlib
```text
