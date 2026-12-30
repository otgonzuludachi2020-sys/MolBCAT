# ESOL Scaffold-Overlap-Free Pretraining Experiment

## Overview

This experiment investigates the effect of removing ESOL scaffold-overlapping molecules from the ZINC250K pretraining dataset before self-supervised GRU pretraining.

The original MolBCAT architecture, GRU pretraining procedure, and downstream evaluation framework are retained. The main difference is the use of a filtered ZINC pretraining dataset to reduce scaffold overlap with ESOL.

## Directory Structure

```text
esol_scaffold_overlap/
│
├── configs/
│   ├── pretrain_filtered.yaml
│   └── regression_filtered.yaml
│
├── data/
│   └── zinc250k_esol_filtered.csv
│
├── scripts/
│   ├── pretrain_filtered.py
│   └── train_esol_filtered.py
│
├── weights/
│   ├── filtered_checkpoint_latest.pt
│   ├── filtered_encoder_epoch10.pt
│   └── filtered_vocab.json
│
└── README.md
```

## Experimental Workflow

The experiment consists of two stages:

1. Filtered ZINC pretraining using masked-SMILES GRU self-supervised learning.
2. Downstream ESOL molecular property prediction using the filtered pretrained GRU encoder within the original MolBCAT architecture.

## 1. Filtered ZINC Pretraining

The filtered dataset is:

`data/zinc250k_esol_filtered.csv`

The GRU encoder is pretrained using masked-SMILES prediction.

Run from the main MolBCAT project root:

```bash
python experiments/esol_scaffold_overlap/scripts/pretrain_filtered.py \
    --config experiments/esol_scaffold_overlap/configs/pretrain_filtered.yaml
```

The resulting pretrained encoder and vocabulary are saved in the experiment-specific `weights/` directory.

To resume interrupted pretraining:

```bash
python experiments/esol_scaffold_overlap/scripts/pretrain_filtered.py \
    --config experiments/esol_scaffold_overlap/configs/pretrain_filtered.yaml \
    --resume
```

## 2. ESOL Downstream Evaluation

The filtered pretrained encoder is loaded into the original MolBCAT architecture.

The downstream experiment evaluates:

- GRU_Frozen
- GRU_Finetune
- MolBCAT

Evaluation uses five-fold scaffold-based cross-validation with an inner scaffold-disjoint validation partition.

Hyperparameter selection is performed independently within each outer fold using its corresponding training and validation data. The outer test fold is reserved for final evaluation.

Run the ESOL experiment:

```bash
python experiments/esol_scaffold_overlap/scripts/train_esol_filtered.py \
    --config experiments/esol_scaffold_overlap/configs/regression_filtered.yaml
```

## 3. Evaluation Metrics

The following regression metrics are reported:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)

Results are summarized across the five outer folds using mean and standard deviation.

## 4. Output Files

The downstream evaluation generates:

```text
results/
├── fold_results.json
├── fold_results_partial.json
├── summary.json
├── fold_1_indices.json
├── fold_2_indices.json
├── fold_3_indices.json
├── fold_4_indices.json
├── fold_5_indices.json
└── weights/
    ├── fold_1_MolBCAT_filtered.pt
    ├── fold_2_MolBCAT_filtered.pt
    ├── fold_3_MolBCAT_filtered.pt
    ├── fold_4_MolBCAT_filtered.pt
    └── fold_5_MolBCAT_filtered.pt
```

## 5. Reproducibility

This experiment reuses the original MolBCAT implementation for model construction, training, hyperparameter tuning, scaffold splitting, and evaluation.

Only the pretraining dataset is changed to the filtered ZINC dataset.

The experiment-specific dataset, configurations, and scripts are provided separately to maintain reproducibility without duplicating the original implementation.

All experiments should be executed from the main MolBCAT project root.