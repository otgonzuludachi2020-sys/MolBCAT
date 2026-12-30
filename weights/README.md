# Pretrained Model Weights

The pretrained GRU encoder and five-fold MolBCAT regression checkpoints used in the revised experiments are publicly available through Google Drive.

**[Download Model Weights (Google Drive)](https://drive.google.com/drive/u/0/folders/1WtWhfcbG1HVKLm0ZiR6H8VHdiGX7alp8)**

## 1. Available Checkpoints

The Google Drive folder contains the following files:

```text
Weights/
├── pretrained_encoder_epoch10.pt
├── vocab.json
├── ESOL.zip
└── Lipophilicity.zip
```

The two ZIP archives contain five fold-level MolBCAT checkpoints each.

**ESOL.zip**
```text
ESOL/
├── fold_1_MolBCAT.pt
├── fold_2_MolBCAT.pt
├── fold_3_MolBCAT.pt
├── fold_4_MolBCAT.pt
└── fold_5_MolBCAT.pt
```

**Lipophilicity.zip**
```text
Lipophilicity/
├── fold_1_MolBCAT.pt
├── fold_2_MolBCAT.pt
├── fold_3_MolBCAT.pt
├── fold_4_MolBCAT.pt
└── fold_5_MolBCAT.pt
```

## 2. Setup Instructions

### Step 1: Download the pretrained encoder

Download the following files from Google Drive and place them in the repository's `weights/` directory:

- `pretrained_encoder_epoch10.pt`
- `vocab.json`

### Step 2: Download the regression checkpoints

Download `ESOL.zip` and `Lipophilicity.zip`, extract them, and organize the files as follows:

```text
weights/
├── pretrained_encoder_epoch10.pt
├── vocab.json
├── ESOL/
│   ├── fold_1_MolBCAT.pt
│   ├── fold_2_MolBCAT.pt
│   ├── fold_3_MolBCAT.pt
│   ├── fold_4_MolBCAT.pt
│   └── fold_5_MolBCAT.pt
└── Lipophilicity/
    ├── fold_1_MolBCAT.pt
    ├── fold_2_MolBCAT.pt
    ├── fold_3_MolBCAT.pt
    ├── fold_4_MolBCAT.pt
    └── fold_5_MolBCAT.pt
```

## 3. Molecular Property Prediction

The released MolBCAT regression checkpoints can be used for ESOL and Lipophilicity prediction.

**Single SMILES prediction (ESOL):**

```bash
python main.py predict \
    --dataset ESOL \
    --model MolBCAT \
    --fold 1 \
    --smiles "CCO"
```

**Single SMILES prediction (Lipophilicity):**

```bash
python main.py predict \
    --dataset Lipophilicity \
    --model MolBCAT \
    --fold 1 \
    --smiles "CCO"
```

### Selecting a Fold

Use `--fold` to select one of the five available fold-level checkpoints (`1`–`5`). The default fold is 1.

For prediction, the corresponding dataset checkpoint and the shared `vocab.json` file must be available.

## 4. Checkpoint Availability

The currently released five-fold checkpoints include MolBCAT regression models for ESOL and Lipophilicity, together with the pretrained GRU encoder and vocabulary.

Classification checkpoints from the revised five-fold experiments are not included in this Google Drive release.

ChemBERTa uses the publicly available `DeepChem/ChemBERTa-77M-MTR` pretrained model from Hugging Face.

## 5. Experimental Protocol

The released regression checkpoints correspond to the revised five-fold scaffold-based evaluation protocol.

- Five outer scaffold-based folds
- Scaffold-disjoint training, validation, and test partitions
- Fold-specific hyperparameter selection
- Evaluation on untouched outer test folds

The reported regression results are summarized as mean ± standard deviation across the five outer folds.