# Official Implementation for KDD'27 "Causal Subgraph Identification with Minimal Assumptions: A Unified Principle for Graph Generalization"

## Setup
- Install PyTorch (>=1.6.0), PyG (>=2.0), and RDKit (>=2020.09.5). We suggest PyTorch (==1.10.1), PyG (==2.0.3), RDKit (==2020.09.5).
- Setup GOOD: 
```shell
pip install -e .
```

## Dataset

Dataset downloading URL
```shell
Motif https://drive.google.com/file/d/15YRuZG6wI4HF7QgrLI52POKjuObsOyvb/view?usp=sharing
Hiv https://drive.google.com/file/d/1CoOqYCuLObnG5M0D8a2P2NyL61WjbCzo/view?usp=sharing
CMNIST https://drive.google.com/file/d/1F2r2kVmA0X07AXyap9Y_rOM6LipDzwhq/view?usp=sharing
SST2 https://drive.google.com/file/d/1lGNMbQebKIbS-NnbPxmY4_uDGI7EWXBP/view?usp=sharing
Twitter https://drive.google.com/file/d/1um-ruqg58ULRkMZLOekF5FmLv4ZhGDnS/view?usp=sharing
```

## Run an example
```shell
goodtg --config_path GOOD_configs/GOODTwitter/length/concept/DSE.yaml --gpu_idx 0
```
## Training
```shell
# search best params
nohup goodtl --sweep_root sweep_configs --launcher MultiLauncher --allow_datasets GOODMotif --allow_domains basis --allow_shifts concept --allow_algs DSE --allow_devices 0 1 2 3 &
# save best params
goodtl --sweep_root sweep_configs --final_root final_configs --launcher HarvestLauncher --allow_datasets GOODMotif --allow_domains basis --allow_shifts concept --allow_algs DSE
# run multi rounds of best param
nohup goodtl --config_root final_configs --launcher MultiLauncher --allow_datasets GOODMotif --allow_domains basis --allow_shifts concept --allow_algs DSE --allow_devices 0 1 2 3 --allow_rounds 1 2 3 &
# get evaluation
goodtl --config_root final_configs --launcher HarvestLauncher --allow_datasets GOODMotif --allow_domains basis --allow_shifts concept --allow_algs DSE --allow_rounds 1 2 3
```
