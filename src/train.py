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


def beta_nll_loss(mu, logvar, y, beta: float = 0.5):
    """Gaussian NLL, weighted by a detached power of the predicted variance.

    Plain NLL has a well-known failure mode: the cheapest way to reduce loss on
    a hard sample is to inflate its variance rather than predict it better, so
    the mean fit degrades exactly where it matters. beta-NLL (Seitzer et al.,
    2022) scales each term by var^beta with the gradient detached, which
    restores most of the MSE-like weighting while still learning variance.
    beta=0 is plain NLL, beta=1 recovers MSE-weighted training.
    """
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var)
    if beta > 0:
        nll = nll * var.detach() ** beta
    return nll.mean()


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, name: str, *, in_dim: int, global_dim: int = 0):
    hetero = bool(cfg["model"].get("heteroscedastic", False))
    if name == "baseline":
        if hetero:
            from .models.baseline import HeteroscedasticDeltaMLP
            return HeteroscedasticDeltaMLP(
                in_dim, cfg["model"]["head_hidden"], cfg["model"]["dropout"]
            )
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
            heteroscedastic=hetero,
            embed_proj_dim=cfg["gnn"].get("embed_proj_dim"),
            embed_dropout=cfg["gnn"].get("embed_dropout", 0.3),
            global_dim=global_dim,
            global_proj_dim=cfg["gnn"].get("global_proj_dim", 128),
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
    hetero = bool(cfg["model"].get("heteroscedastic", False))
    beta = float(cfg["train"].get("nll_beta", 0.5))
    # Huber for point models: ddG has real outliers and MSE chases them.
    huber = torch.nn.HuberLoss(delta=1.0)
    # A few epochs of plain regression first. Starting straight on NLL lets the
    # variance head absorb error before the mean head has learned anything.
    warmup = int(cfg["train"].get("nll_warmup_epochs", 3)) if hetero else 0

    # Model selection criterion. For a heteroscedastic model this MUST be the
    # validation NLL, not RMSE: selecting on RMSE is blind to variance quality,
    # so the chosen checkpoint can have an excellent mean and an untrained
    # variance head -- which is exactly what happened the first time this ran.
    best = {"score": float("inf"), "rmse": float("inf"), "state": None, "epoch": -1}
    bad_epochs = 0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = _to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            target = _targets(batch)
            if hetero:
                mu, logvar = out
                loss = (huber(mu, target) if epoch < warmup
                        else beta_nll_loss(mu, logvar, target, beta))
                n_in_batch = len(mu)
            else:
                loss = huber(out, target)
                n_in_batch = len(out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * n_in_batch
        sched.step()

        y, yhat, logvar = predict(model, val_loader, device)
        m = point_metrics(y, yhat)

        if hetero and logvar is not None:
            var = np.exp(logvar)
            val_nll = float(np.mean(0.5 * (logvar + (y - yhat) ** 2 / var)))
            score = val_nll
            extra = f"  val_nll {val_nll:.4f}  mean_sigma {float(np.sqrt(var).mean()):.3f}"
        else:
            score = m.rmse
            extra = ""

        print(f"{log_prefix}epoch {epoch:3d}  train_loss {total / max(1, len(y)):.4f}  "
              f"val_rmse {m.rmse:.3f}  val_rho {m.spearman:.3f}{extra}")

        # Nothing is selectable while the variance head is still frozen out by
        # the warmup: its NLL would be compared against a different objective.
        if epoch < warmup:
            continue

        if score < best["score"] - 1e-4:
            best = {"score": score, "rmse": m.rmse,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()},
                    "epoch": epoch}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["train"]["patience"]:
                label = "nll" if hetero else "rmse"
                print(f"{log_prefix}early stop at epoch {epoch} "
                      f"(best {best['epoch']}, {label} {best['score']:.4f}, "
                      f"rmse {best['rmse']:.3f})")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, best


@torch.no_grad()
def predict(model, loader, device: str):
    """Returns (y, mu, log_var). log_var is None for point models."""
    model.eval()
    ys, mus, logvars = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        out = model(batch)
        if isinstance(out, tuple):
            mu, logvar = out
            logvars.append(logvar.detach().cpu().numpy())
        else:
            mu = out
        mus.append(mu.detach().cpu().numpy())
        ys.append(_targets(batch).detach().cpu().numpy())
    return (
        np.concatenate(ys),
        np.concatenate(mus),
        np.concatenate(logvars) if logvars else None,
    )


def build_dataset(cfg: dict, name: str, records: pd.DataFrame):
    """Build the dataset ONCE for a run. Returns (dataset, in_dim, kind).

    Previously a fresh dataset was constructed per ensemble member per fold,
    which re-parsed all 341 PDB structures 25 times and reloaded the embedding
    cache with them. Interfaces are expensive and identical across folds, so
    the dataset is built once here and folds are taken as Subsets.
    """
    if name in ("baseline", "esm_lora"):
        cache = Path(cfg["data"].get("embedding_cache",
                                     "data/processed/esm_embeddings.pt"))
        ds = SequencePairDataset(records, cache)
        return ds, ds.dim, "tensor", 0

    node_cache = cfg["gnn"].get("node_embedding_cache") if cfg["gnn"].get(
        "use_node_embeddings", True) else None
    delta_cache = (cfg["data"].get("embedding_cache",
                                   "data/processed/esm_embeddings.pt")
                   if cfg["gnn"].get("use_delta_embedding", True) else None)
    ds = InterfaceGraphDataset(
        records,
        Path(cfg["data"]["pdb_dir"]),
        node_embeddings=Path(node_cache) if node_cache else None,
        cutoff=cfg["gnn"]["interface_cutoff"],
        knn=cfg["gnn"]["knn"],
        radius=cfg["gnn"]["radius"],
        delta_embeddings=Path(delta_cache) if delta_cache else None,
    )
    sample = ds[0]
    in_dim = int(sample.x.shape[-1])
    global_dim = int(sample.graph_delta.shape[-1]) if hasattr(sample, "graph_delta") else 0
    return ds, in_dim, "graph", global_dim


def prewarm(ds, kind: str) -> None:
    """Touch every record once so interfaces and graphs are cached up front.

    Doing this before training means the per-fold loaders are cheap, and any
    structure that cannot be processed surfaces now rather than mid-epoch.
    """
    if kind != "graph":
        return
    from tqdm import tqdm
    failures = 0
    for i in tqdm(range(len(ds)), desc="building interface graphs"):
        try:
            ds[i]
        except Exception:  # noqa: BLE001 - counted and reported below
            failures += 1
    print(ds.report())
    if failures:
        print(f"[warn] {failures} records could not be built into graphs")


def make_loaders(kind: str, ds, batch_size: int, train_idx, val_idx):
    from torch.utils.data import Subset

    tr_set, va_set = Subset(ds, list(train_idx)), Subset(ds, list(val_idx))
    if kind == "tensor":
        return (
            DataLoader(tr_set, batch_size=batch_size, shuffle=True),
            DataLoader(va_set, batch_size=batch_size * 2, shuffle=False),
        )
    from torch_geometric.loader import DataLoader as GeoLoader
    return (
        GeoLoader(tr_set, batch_size=batch_size, shuffle=True),
        GeoLoader(va_set, batch_size=batch_size * 2, shuffle=False),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config/base.yaml"))
    ap.add_argument("--model", default=None, choices=["baseline", "esm_lora", "gnn"])
    ap.add_argument("--ensemble", type=int, default=None)
    ap.add_argument("--max-folds", type=int, default=None,
                    help="Train on only the first N folds. For sanity-checking a "
                         "config quickly; out-of-fold coverage will be partial.")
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

    dataset, in_dim, kind, global_dim = build_dataset(cfg, name, dev)
    prewarm(dataset, kind)
    print(f"[data] {len(dataset)} records, node dim {in_dim}, "
          f"graph-level dim {global_dim}\n")

    folds = cv_folds(dev, strategy=cfg["split"]["strategy"], n_folds=cfg["split"]["n_folds"])
    if args.max_folds:
        folds = folds[: args.max_folds]
        print(f"[debug] limited to {len(folds)} fold(s); OOF coverage is partial\n")
    hetero = bool(cfg["model"].get("heteroscedastic", False))
    oof = np.full((n_ens, len(dev)), np.nan, dtype=np.float32)
    oof_logvar = np.full((n_ens, len(dev)), np.nan, dtype=np.float32) if hetero else None

    for member in range(n_ens):
        set_seed(cfg["seed"] + member)
        for fold, (tr_idx, va_idx) in enumerate(folds):
            tr, va = make_loaders(kind, dataset, cfg["train"]["batch_size"],
                                  tr_idx, va_idx)
            model = build_model(cfg, name, in_dim=in_dim,
                                global_dim=global_dim).to(args.device)
            if member == 0 and fold == 0:
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"[model] {n_params:,} trainable parameters for "
                      f"{len(folds[0][0]):,} training records\n")
            prefix = f"[m{member} f{fold}] "
            model, best = train_one(model, tr, va, cfg, args.device, log_prefix=prefix)
            _, yhat, logvar = predict(model, va, args.device)
            oof[member, va_idx] = yhat
            if oof_logvar is not None and logvar is not None:
                oof_logvar[member, va_idx] = logvar
            torch.save(model.state_dict(), run_dir / f"{name}_m{member}_f{fold}.pt")

    covered = ~np.all(np.isnan(oof), axis=0)
    payload = dict(
        predictions=oof,
        y=dev["ddg"].to_numpy(),
        complex_key=dev["complex_key"].to_numpy(),
        mutation_str=dev["mutation_str"].to_numpy(),
        n_mutations=dev["n_mutations"].to_numpy(),
        covered=covered,
    )
    if oof_logvar is not None:
        payload["log_vars"] = oof_logvar
    np.savez(run_dir / "oof.npz", **payload)
    if not covered.all():
        print(f"[warn] out-of-fold predictions cover {covered.sum()}/{len(covered)} "
              f"records; metrics below are on the covered subset only")
    mean_oof = np.nanmean(oof[:, covered], axis=0)
    m = point_metrics(dev["ddg"].to_numpy()[covered], mean_oof)
    (run_dir / "oof_metrics.json").write_text(json.dumps(m.as_dict(), indent=2))
    print(f"\n[oof] {json.dumps(m.as_dict(), indent=2)}")
    print(f"[ok] run written to {run_dir}")


if __name__ == "__main__":
    main()
