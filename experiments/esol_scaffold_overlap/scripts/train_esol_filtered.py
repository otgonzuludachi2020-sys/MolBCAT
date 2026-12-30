"""Filtered-ZINC ESOL scaffold-CV experiment. Run from MolBCAT project root."""
import os, sys, json, copy, argparse, importlib.util
from pathlib import Path
import numpy as np
import torch, yaml
from datasets import load_dataset
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]

if not (ROOT / "scripts" / "train_reg.py").exists():
    raise RuntimeError("Cannot locate scripts/train_reg.py")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the project's exact implementations
spec = importlib.util.spec_from_file_location(
    "original_train_reg",
    ROOT / "scripts" / "train_reg.py"
)

if spec is None or spec.loader is None:
    raise RuntimeError("Cannot load scripts/train_reg.py")

tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

# Reuse the project's exact implementations of model tuning/building and splitting.
spec = importlib.util.spec_from_file_location('original_train_reg', ROOT / 'scripts' / 'train_reg.py')
if spec is None or spec.loader is None:
    raise RuntimeError('Cannot locate scripts/train_reg.py. Run this script from the MolBCAT project root.')
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

from src.utils import set_seed, get_device, load_vocab, load_pretrained_encoder
from src.evaluation import calc_reg_metrics
from src.dataset import filter_valid, encode_smiles, make_gru_loaders, scaffold_kfold_split_regression, scaffold_train_val_split_regression, check_scaffold_disjoint, CrossAttnDataset, crossattn_collate
from src.models import MolBCAT
from src.trainer import train_gru, train_molbcat, infer_gru, infer_molbcat


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/esol_scaffold_overlap/configs/regression_filtered.yaml')
    args = ap.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute(): cfg_path = ROOT / cfg_path
    with open(cfg_path, encoding='utf-8') as f: cfg = yaml.safe_load(f)

    for section, key in [('weights','pretrained_encoder'), ('weights','vocab'), ('output','save_dir')]:
        p = Path(cfg[section][key])
        if not p.is_absolute(): cfg[section][key] = str(ROOT / p)

    device = get_device()
    print('Device:', device)
    print('Encoder:', cfg['weights']['pretrained_encoder'])
    print('Vocab:', cfg['weights']['vocab'])
    vocab = load_vocab(cfg['weights']['vocab'])
    ds_cfg = next(d for d in cfg['data']['datasets'] if d['name'] == 'ESOL')
    ds = load_dataset(ds_cfg['hf'])['train']
    smiles, labels = filter_valid(ds['SMILES'], ds[ds_cfg['col']], task='reg')
    print('Valid ESOL molecules:', len(smiles))

    folds = scaffold_kfold_split_regression(smiles, labels, cfg['split']['n_folds'], cfg['split']['random_seed'])
    outdir = Path(cfg['output']['save_dir']); outdir.mkdir(parents=True, exist_ok=True)
    fold_results = []
    pin = torch.cuda.is_available(); workers = 2

    for fold_id, test_idx in enumerate(folds):
        fold = fold_id + 1
        test_set = set(test_idx)
        dev_idx = [i for i in range(len(smiles)) if i not in test_set]
        train_idx, val_idx = scaffold_train_val_split_regression(
            smiles, dev_idx, val_ratio=cfg['split']['inner_val_ratio'], seed=cfg['split']['random_seed'] + fold_id)
        overlap = check_scaffold_disjoint(smiles, train_idx, val_idx, test_idx)
        print(f'Fold {fold} scaffold overlap: {overlap}')
        if any(overlap.values()): raise RuntimeError(f'Scaffold overlap in fold {fold}: {overlap}')

        Xtr, ytr = [smiles[i] for i in train_idx], [labels[i] for i in train_idx]
        Xv, yv = [smiles[i] for i in val_idx], [labels[i] for i in val_idx]
        Xte, yte = [smiles[i] for i in test_idx], [labels[i] for i in test_idx]
        print(f'\nFold {fold}: train={len(Xtr)}, val={len(Xv)}, test={len(Xte)}')

        base_seed = cfg['split']['random_seed'] + fold * 100
        hps = {
            'GRU_Frozen': tr.tune_gru(cfg, Xtr, ytr, Xv, yv, vocab, device, 'frozen', 'gru_frozen', base_seed + 10),
            'GRU_Finetune': tr.tune_gru(cfg, Xtr, ytr, Xv, yv, vocab, device, 'finetune', 'gru_finetune', base_seed + 20),
            'MolBCAT': tr.tune_molbcat(cfg, Xtr, ytr, Xv, yv, vocab, device, base_seed + 40),
        }
        results = {}

        for name, mode in [('GRU_Frozen','frozen'), ('GRU_Finetune','finetune')]:
            set_seed(base_seed)
            train_loader, val_loader = make_gru_loaders(Xtr, ytr, Xv, yv, vocab, cfg['model']['max_len'], cfg['training']['batch_size'])
            hp = hps[name]
            model = tr.build_gru(cfg, len(vocab), hp.get('hidden', cfg['model']['hidden_dim']), device, mode)
            model, _ = train_gru(model, train_loader, val_loader, None, hp['lr'], cfg['training']['epochs'], cfg['training']['early_stop'], 'reg', device)
            xt = torch.tensor([encode_smiles(s, vocab, cfg['model']['max_len']) for s in Xte], dtype=torch.long)
            pred = infer_gru(model, xt, 'reg', 256, device)
            results[name] = calc_reg_metrics(yte, pred)

        set_seed(base_seed)
        train_ds = CrossAttnDataset(Xtr, ytr, vocab, cfg['model']['max_len'])
        val_ds = CrossAttnDataset(Xv, yv, vocab, cfg['model']['max_len'])
        test_ds = CrossAttnDataset(Xte, yte, vocab, cfg['model']['max_len'])
        train_loader = DataLoader(train_ds, batch_size=cfg['training']['batch_size'], shuffle=True, collate_fn=crossattn_collate, num_workers=workers, pin_memory=pin)
        val_loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'], collate_fn=crossattn_collate, num_workers=workers, pin_memory=pin)
        test_loader = DataLoader(test_ds, batch_size=cfg['training']['batch_size'], collate_fn=crossattn_collate, num_workers=workers, pin_memory=pin)
        model = MolBCAT(len(vocab), cfg['model']['emb_dim'], cfg['model']['hidden_dim'], cfg['model']['gin_hidden_dim'], cfg['model']['node_feat_dim'], cfg['model']['nhead']).to(device)
        model.pad_id = vocab.get('<PAD>', 0)
        load_pretrained_encoder(model.gru_encoder, cfg['weights']['pretrained_encoder'], device)
        hp = hps['MolBCAT']
        trained = train_molbcat(model, train_loader, val_loader, None, hp['lr_encoder'], hp['lr_head'], cfg['training'].get('molbcat_epochs', cfg['training']['epochs']), cfg['training']['early_stop'], 'reg', device)
        model, _, tr_curve, val_curve, tr_r2, val_r2 = trained
        pred, true = infer_molbcat(model, test_loader, 'reg', device)
        results['MolBCAT'] = calc_reg_metrics(true, pred)
        results['MolBCAT'].update({'train_rmse_curve':tr_curve,'val_rmse_curve':val_curve,'train_r2_curve':tr_r2,'val_r2_curve':val_r2,'test_y_true':np.asarray(true).tolist(),'test_y_pred':np.asarray(pred).tolist()})
        wdir = outdir / 'weights'; wdir.mkdir(parents=True, exist_ok=True)
        wpath = wdir / f'fold_{fold}_MolBCAT_filtered.pt'
        torch.save({'dataset':'ESOL','fold':fold,'model_state_dict':model.state_dict(),'hyperparameters':hp}, wpath)
        results['MolBCAT']['weights_path'] = str(wpath)

        for name, m in results.items(): print(f"  {name}: RMSE={m['RMSE']:.5f}, MAE={m['MAE']:.5f}, R2={m['R2']:.5f}")
        fold_results.append({'fold':fold,'n_train':len(Xtr),'n_val':len(Xv),'n_test':len(Xte),'train_indices':list(map(int,train_idx)),'val_indices':list(map(int,val_idx)),'test_indices':list(map(int,test_idx)),'hyperparameters':hps,'results':results})
        save_json(outdir / 'fold_results_partial.json', fold_results)
        save_json(outdir / f'fold_{fold}_indices.json', {'fold':fold,'train_indices':list(map(int,train_idx)),'val_indices':list(map(int,val_idx)),'test_indices':list(map(int,test_idx))})

    save_json(outdir / 'fold_results.json', fold_results)
    summary = {'Dataset':'ESOL','Pretraining':'Filtered_ZINC_without_ESOL_scaffolds'}
    for name in ('GRU_Frozen','GRU_Finetune','MolBCAT'):
        for metric in ('RMSE','MAE','R2'):
            vals = [float(f['results'][name][metric]) for f in fold_results]
            summary[f'{name}_{metric}_mean'] = float(np.mean(vals))
            summary[f'{name}_{metric}_std'] = float(np.std(vals, ddof=1))
    save_json(outdir / 'summary.json', summary)
    print('\nSummary saved:', outdir / 'summary.json')

if __name__ == '__main__': main()
