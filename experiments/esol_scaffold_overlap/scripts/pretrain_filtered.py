
"""
Filtered ZINC250K masked-SMILES GRU pretraining.

Run from MolBCAT project root:

python experiments/esol_scaffold_overlap/scripts/pretrain_filtered.py \
    --config experiments/esol_scaffold_overlap/configs/pretrain_filtered.yaml
"""

import os
import sys
import json
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from torch.utils.data import Dataset, DataLoader



ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="experiments/esol_scaffold_overlap/configs/pretrain_filtered.yaml"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the filtered pretraining checkpoint."
    )

    return parser.parse_args()


class SMILESEncoder(nn.Module):

    def __init__(self, vocab_size, emb_dim, hidden_dim):
        super().__init__()

        self.emb = nn.Embedding(
            vocab_size,
            emb_dim,
            padding_idx=0
        )

        self.gru = nn.GRU(
            emb_dim,
            hidden_dim,
            batch_first=True
        )

        self.head = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.head(h)


class MaskedSMILESDataset(Dataset):

    def __init__(self, smiles, vocab, max_len, mask_prob):

        self.data = [
            self._encode(s, vocab, max_len)
            for s in smiles
        ]

        self.vocab = vocab
        self.mask_prob = mask_prob

    @staticmethod
    def _encode(smiles, vocab, max_len):

        seq = (
            [vocab["<CLS>"]]
            + [
                vocab.get(c, vocab["<UNK>"])
                for c in smiles
            ][:max_len - 1]
        )

        seq += [vocab["<PAD>"]] * (max_len - len(seq))

        return seq

    def _mask(self, seq):

        inp = seq.copy()
        tgt = [-100] * len(seq)

        for i in range(1, len(seq)):

            if seq[i] == self.vocab["<PAD>"]:
                continue

            if random.random() < self.mask_prob:

                tgt[i] = seq[i]

                r = random.random()

                if r < 0.8:

                    inp[i] = self.vocab["<MASK>"]

                elif r < 0.9:

                    inp[i] = random.randint(
                        4,
                        len(self.vocab) - 1
                    )

        return inp, tgt

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        x, y = self._mask(self.data[idx])

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long)
        )



def save_pretrain_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    vocab_size
):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    temp_path = path + ".tmp"

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "vocab_size": vocab_size,
        },
        temp_path
    )

    os.replace(temp_path, path)


def load_pretrain_checkpoint(
    path,
    model,
    optimizer,
    device,
    vocab_size
):

    if not os.path.exists(path):
        return 0

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["vocab_size"] != vocab_size:
        raise ValueError(
            "Checkpoint vocabulary size does not match current vocabulary."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    print(
        f"Resuming from epoch {checkpoint['epoch']}"
    )

    return int(checkpoint["epoch"])



def load_filtered_smiles(cfg):

    csv_path = Path(cfg["data"]["csv_path"])

    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Filtered CSV not found: {csv_path}"
        )

    column = cfg["data"].get(
        "smiles_column",
        "smiles"
    )

    df = pd.read_csv(csv_path)

    if column not in df.columns:
        raise ValueError(
            f"SMILES column '{column}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    smiles = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    smiles = [
        s for s in smiles.tolist()
        if s
    ]

    num_samples = cfg["data"].get(
        "num_samples",
        len(smiles)
    )

    smiles = smiles[:num_samples]

    if not smiles:
        raise ValueError("No valid SMILES found.")

    print(f"Filtered ZINC molecules: {len(smiles)}")

    return smiles


def build_vocab(smiles, vocab_path):

    chars = sorted(set("".join(smiles)))

    vocab = {
        c: i + 4
        for i, c in enumerate(chars)
    }

    vocab["<PAD>"] = 0
    vocab["<MASK>"] = 1
    vocab["<CLS>"] = 2
    vocab["<UNK>"] = 3

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)

    print(f"Filtered vocabulary size: {len(vocab)}")

    return vocab


def main():

    args = parse_args()

    config_path = Path(args.config)

    if not config_path.is_absolute():
        config_path = ROOT / config_path

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["training"]["seed"])

    device = get_device()

    save_dir = Path(cfg["output"]["save_dir"])

    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir

    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("FILTERED ZINC GRU PRETRAINING")
    print("=" * 65)


    smiles = load_filtered_smiles(cfg)

    vocab_path = save_dir / cfg["output"]["vocab_file"]

    if vocab_path.exists():

        if not args.resume:
            raise FileExistsError(
                f"Vocabulary already exists: {vocab_path}\n"
                "Use --resume only for an existing experiment."
            )

        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)

        print("Loaded existing filtered vocabulary.")

    else:

        if args.resume:
            raise FileNotFoundError(
                "Cannot resume: filtered vocabulary is missing."
            )

        vocab = build_vocab(
            smiles,
            str(vocab_path)
        )


    dataset = MaskedSMILESDataset(
        smiles,
        vocab,
        cfg["training"]["max_len"],
        cfg["training"]["mask_prob"]
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device == "cuda")
    )

    if len(loader) == 0:
        raise ValueError("No training batches available.")

    print(f"Training batches per epoch: {len(loader)}")


    model = SMILESEncoder(
        len(vocab),
        cfg["model"]["emb_dim"],
        cfg["model"]["hidden_dim"]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"]
    )

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=-100
    )



    checkpoint_path = str(
        save_dir / cfg["output"]["checkpoint_file"]
    )

    if args.resume:

        start_epoch = load_pretrain_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            device,
            len(vocab)
        )

    else:

        if os.path.exists(checkpoint_path):
            raise FileExistsError(
                "Checkpoint already exists. "
                "Use --resume or select a new output directory."
            )

        start_epoch = 0


    total_epochs = cfg["training"]["epochs"]

    for epoch in range(start_epoch + 1, total_epochs + 1):

        model.train()

        losses = []

        for xb, yb in loader:

            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)

            loss = loss_fn(
                logits.reshape(-1, len(vocab)),
                yb.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        avg_loss = float(np.mean(losses))

        print(
            f"Epoch {epoch:02d}/{total_epochs} "
            f"| Loss = {avg_loss:.4f}"
        )

        # Save resumable checkpoint
        save_pretrain_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch,
            len(vocab)
        )

        # Save encoder
        encoder_path = save_dir / cfg["output"]["encoder_file"].format(
            epoch=epoch
        )

        torch.save(
            model.state_dict(),
            encoder_path
        )

        print(f"Saved: {encoder_path}")

    print("\nFILTERED ZINC PRETRAINING COMPLETE")
    print(f"Encoder: {encoder_path}")
    print(f"Vocabulary: {vocab_path}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
