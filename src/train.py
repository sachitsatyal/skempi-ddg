"""Train one model, or an ensemble of them, with grouped CV.

    python -m src.train --config config/base.yaml --model baseline
    python -m src.train --config config/base.yaml --model gnn --ensemble 5

Everything is seeded per ensemble member. Out-of-fold predictions are written
to runs/<name>/oof.npz, which is what evaluate.py and the conformal calibration
consume -- never calibrate on data a member trained on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .calibration.metrics import point_metrics
from .data.dataset import SequencePairDataset, InterfaceGraphDataset
from .data.splits import cv_folds, holdout_split, split_report


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, name: str, *, in_dim: int):
    if name == "baseline":
        from .models.baseline import DeltaMLP
        return DeltaMLP(in_dim, cfg["model"]["head_hidden"], cfg["model"]["dropout"])
    if name == "esm_lora":
        from .models.esm_lora import ESMLoRARegressor
        return ESMLoRARegressor(
            cfg["model"]["esm_checkpoint"],
            r=cfg["lora"]["r"],
            alpha=cfg["lora"]["alpha"],
            lora_dropout=cfg["lora"]["dropout"],
            target_modules=tuple(cfg["lora"]["target_modules"]),
            head_hidden=cfg["model"]["head_hidden"],
            dropout=cfg["model"]["dropout"],
        )
    if name == "gnn":
        from .models.gnn import InterfaceGNN
        return InterfaceGNN(
            in_dim,
            hidden=cfg["gnn"]["hidden"],
            n_layers=cfg["gnn"]["n_layers"],
            dropout=cfg["model"]["dropout"],
            cutoff=cfg["gnn"]["radius"],
        )
    raise ValueError(f"unknown model: {name}")


def _to_device(batch, device):
    if isinstance(batch, dict):
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    return batch.to(device)


def _targets(batch):
    return batch["y"] if isinstance(batch, dict) else batch.y.view(-1)


def train_one(
    model, train_loader, val_loader, cfg: dict, device: str, *, log_prefix: str = ""
):
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    loss_fn = torch.nn.HuberLoss(delta=1.0)   # ddG has real outliers; MSE chases them

    best = {"rmse": float("inf"), "state": None, "epoch": -1}
    bad_epochs = 0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = _to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = loss_fn(pred, _targets(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(pred)
        sched.step()

        y, yhat = predict(model, val_loader, device)
        m = point_metrics(y, yhat)
        print(f"{log_prefix}epoch {epoch:3d}  train_loss {total / max(1, len(y)):.4f}  "
              f"val_rmse {m.rmse:.3f}  val_rho {m.spearman:.3f}")

        if m.rmse < best["rmse"] - 1e-4:
            best = {"rmse": m.rmse, "state": {k: v.detach().cpu().clone()
                                              for k, v in model.state_dict().items()},
                    "epoch": epoch}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["train"]["patience"]:
                print(f"{log_prefix}early stop at epoch {epoch} "
                      f"(best {best['epoch']}, rmse {best['rmse']:.3f})")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, best


@torch.no_grad()
def predict(model, loader, device: str):
    model.eval()
    ys, yhats = [], []
    for batch in loader:
        batch = _to_device(batch, device)
        yhats.append(model(batch).detach().cpu().numpy())
        ys.append(_targets(batch).detach().cpu().numpy())
    return np.concatenate(ys), np.concatenate(yhats)


def make_loaders(cfg: dict, name: str, records: pd.DataFrame, train_idx, val_idx):
    bs = cfg["train"]["batch_size"]
    if name in ("baseline", "esm_lora"):
        cache = Path(cfg["data"].get("embedding_cache",
                                     "data/processed/esm_embeddings.pt"))
        ds = SequencePairDataset(records, cache)
        in_dim = ds.dim
        collate = None
        from torch.utils.data import Subset
        tr = DataLoader(Subset(ds, train_idx), batch_size=bs, shuffle=True)
        va = DataLoader(Subset(ds, val_idx), batch_size=bs * 2, shuffle=False)
    else:
        from torch_geometric.loader import DataLoader as GeoLoader
        ds = InterfaceGraphDataset(
            records,
            Path(cfg["data"]["pdb_dir"]),
            node_embeddings=cfg["data"].get("node_embedding_cache"),
            cutoff=cfg["gnn"]["interface_cutoff"],
            knn=cfg["gnn"]["knn"],
            radius=cfg["gnn"]["radius"],
        )
        in_dim = ds[0].x.shape[-1]
        tr = GeoLoader([ds[i] for i in train_idx], batch_size=bs, shuffle=True)
        va = GeoLoader([ds[i] for i in val_idx], batch_size=bs * 2, shuffle=False)
    return tr, va, in_dim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config/base.yaml"))
    ap.add_argument("--model", default=None, choices=["baseline", "esm_lora", "gnn"])
    ap.add_argument("--ensemble", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    name = args.model or cfg["model"]["name"]
    n_ens = args.ensemble or cfg["train"]["ensemble_size"]
    run_dir = Path("runs") / (args.run_name or name)
    run_dir.mkdir(parents=True, exist_ok=True)

    records = pd.read_parquet(cfg["data"]["processed"])
    dev, test = holdout_split(
        records,
        strategy=cfg["split"]["strategy"],
        test_fraction=cfg["split"]["test_fraction"],
        seed=cfg["seed"],
    )
    print(split_report(dev, test), "\n")
    dev = dev.reset_index(drop=True)
    test.to_parquet(run_dir / "test_records.parquet", index=False)

    folds = cv_folds(dev, strategy=cfg["split"]["strategy"], n_folds=cfg["split"]["n_folds"])
    oof = np.full((n_ens, len(dev)), np.nan, dtype=np.float32)

    for member in range(n_ens):
        set_seed(cfg["seed"] + member)
        for fold, (tr_idx, va_idx) in enumerate(folds):
            tr, va, in_dim = make_loaders(cfg, name, dev, tr_idx, va_idx)
            model = build_model(cfg, name, in_dim=in_dim).to(args.device)
            prefix = f"[m{member} f{fold}] "
            model, best = train_one(model, tr, va, cfg, args.device, log_prefix=prefix)
            _, yhat = predict(model, va, args.device)
            oof[member, va_idx] = yhat
            torch.save(model.state_dict(), run_dir / f"{name}_m{member}_f{fold}.pt")

    np.savez(
        run_dir / "oof.npz",
        predictions=oof,
        y=dev["ddg"].to_numpy(),
        complex_key=dev["complex_key"].to_numpy(),
        mutation_str=dev["mutation_str"].to_numpy(),
    )
    mean_oof = np.nanmean(oof, axis=0)
    m = point_metrics(dev["ddg"].to_numpy(), mean_oof)
    (run_dir / "oof_metrics.json").write_text(json.dumps(m.as_dict(), indent=2))
    print(f"\n[oof] {json.dumps(m.as_dict(), indent=2)}")
    print(f"[ok] run written to {run_dir}")


if __name__ == "__main__":
    main()
