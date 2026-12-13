from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50

from ..config import ROOT, rel, resolve, run_dir
from .extract import _device, letterbox
from .registry import IMAGENET


def model_ckpt_dir(cfg: dict, regime: str) -> Path:
    return ROOT / "data" / "models" / cfg["run_name"] / regime


def compute_state_dict_hash(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        t = state_dict[k].detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def build_scratch_resnet50(init_seed: int = 0) -> nn.Module:
    torch.manual_seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)
    net = resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def _preload_images(paths: list[str], size: int) -> torch.Tensor:
    arr = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        img = letterbox(Image.open(resolve(p)), size)
        arr[i] = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr)


class ScratchTensorDataset(Dataset):
    def __init__(self, images_uint8: torch.Tensor, targets_log: np.ndarray, numbers: np.ndarray,
                 mean, std, augment_flips: bool = False):
        self.images = images_uint8
        self.targets = torch.tensor(targets_log, dtype=torch.float32)
        self.numbers = torch.tensor(numbers, dtype=torch.float32)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.augment_flips = augment_flips

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx].permute(2, 0, 1).float() / 255.0
        if self.augment_flips:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[1])
        x = (x - self.mean) / self.std
        return x, self.targets[idx], self.numbers[idx]


def regression_metrics(pred_log: np.ndarray, true_n: np.ndarray) -> dict:
    pred_log = np.asarray(pred_log, dtype=np.float64)
    true_n = np.asarray(true_n, dtype=np.float64)
    true_log = np.log(true_n)
    pred_n = np.exp(np.clip(pred_log, -20.0, 20.0))
    err = pred_n - true_n
    abs_err = np.abs(err)
    rel_err = abs_err / np.maximum(true_n, 1e-12)
    signed_rel_err = err / np.maximum(true_n, 1e-12)
    rounded = np.rint(pred_n)
    pearson_r = float(np.corrcoef(pred_n, true_n)[0, 1]) if pred_n.std() > 1e-12 and true_n.std() > 1e-12 else np.nan
    log_r = float(np.corrcoef(pred_log, true_log)[0, 1]) if pred_log.std() > 1e-12 and true_log.std() > 1e-12 else np.nan
    sp_r = float(spearmanr(pred_n, true_n).statistic) if pred_n.std() > 1e-12 and true_n.std() > 1e-12 else np.nan
    return dict(
        n_images=int(len(true_n)),
        mae=float(abs_err.mean()),
        rmse=float(np.sqrt((err ** 2).mean())),
        mean_signed_err=float(err.mean()),
        rel_err=float(rel_err.mean()),
        signed_rel_err=float(signed_rel_err.mean()),
        log_bias=float((pred_log - true_log).mean()),
        log_mae=float(np.abs(pred_log - true_log).mean()),
        exact_acc=float((rounded == true_n).mean()),
        tol2_acc=float((np.abs(rounded - true_n) <= 2).mean()),
        pearson_r=pearson_r,
        log_r=log_r,
        spearman_r=sp_r,
    )


def _make_loss(tcfg: dict) -> nn.Module:
    name = tcfg.get("loss", "smooth_l1")
    if name == "mse":
        return nn.MSELoss()
    if name == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(tcfg.get("smooth_l1_beta", 0.1)))
    raise ValueError(f"Unsupported loss: {name}")


@torch.no_grad()
def predict_regressor(net: nn.Module, loader: DataLoader, device: torch.device,
                      criterion: nn.Module | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    net.eval()
    preds, trues = [], []
    tot_loss, n_tot = 0.0, 0
    for xb, yb_log, nb in loader:
        xb = xb.to(device, non_blocking=True)
        yb_log = yb_log.to(device, non_blocking=True)
        out = net(xb).squeeze(-1)
        if criterion is not None:
            tot_loss += float(criterion(out, yb_log).item()) * len(xb)
        n_tot += len(xb)
        preds.append(out.float().cpu().numpy())
        trues.append(nb.cpu().numpy())
    pred_log = np.concatenate(preds) if preds else np.array([], dtype=np.float64)
    true_n = np.concatenate(trues) if trues else np.array([], dtype=np.float64)
    return pred_log, true_n, (tot_loss / max(1, n_tot)) if criterion is not None else np.nan


def evaluate_behavioral_split(net: nn.Module, df: pd.DataFrame, image_size: int, mean, std,
                              device: torch.device, batch_size: int = 64,
                              num_workers: int = 0) -> tuple[dict, pd.DataFrame]:
    imgs = _preload_images(df["image_path"].tolist(), image_size)
    nums = df["number"].to_numpy(dtype=np.float64)
    ds = ScratchTensorDataset(imgs, np.log(nums), nums, mean, std, augment_flips=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    pred_log, true_n, _ = predict_regressor(net, dl, device)
    metrics = regression_metrics(pred_log, true_n)
    pred_df = df[["image_path", "split", "number", "arrangement", "yoke", "yoke_uid"]].copy()
    for c in ("group_size", "n_groups", "log_size", "log_spacing"):
        if c in df.columns:
            pred_df[c] = df[c]
    pred_df["pred_log"] = pred_log
    pred_df["pred_n"] = np.exp(np.clip(pred_log, -20.0, 20.0))
    pred_df["pred_rounded"] = np.rint(pred_df["pred_n"])
    pred_df["signed_err"] = pred_df["pred_n"] - pred_df["number"]
    pred_df["abs_err"] = np.abs(pred_df["signed_err"])
    pred_df["rel_err"] = pred_df["abs_err"] / pred_df["number"]
    return metrics, pred_df


def load_scratch_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    net = resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    return net, ck


def _save_checkpoint(path: Path, net: nn.Module, opt: torch.optim.Optimizer, sched, scaler,
                     meta: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    ckpt_hash = compute_state_dict_hash(sd)
    payload = dict(
        model_state_dict=sd,
        optimizer_state_dict=opt.state_dict(),
        scheduler_state_dict=sched.state_dict() if sched is not None else None,
        scaler_state_dict=scaler.state_dict() if scaler is not None else None,
        ckpt_hash=ckpt_hash,
        **meta,
    )
    torch.save(payload, path)
    return ckpt_hash


def _checkpoint_schedule(tcfg: dict, epochs: int) -> set[int]:
    sched = set(int(e) for e in tcfg.get("checkpoint_epochs", [0, 1, 2, 5, 10, 15, 20, epochs]))
    sched.add(0)
    sched.add(epochs)
    return {e for e in sched if 0 <= e <= epochs}


def _find_resume_checkpoint(ckpt_dir: Path) -> Path | None:
    last_p = ckpt_dir / "last.pt"
    if last_p.exists():
        return last_p
    ep_files = sorted(ckpt_dir.glob("epoch_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ep_files[-1] if ep_files else None


def _save_regime_log(rd: Path, regime: str, seed: int, log_rows: list[dict]) -> None:
    df = pd.DataFrame(log_rows)
    df.to_csv(rd / f"training_log_{regime}.csv", index=False)
    df.to_csv(model_ckpt_dir({"run_name": rd.relative_to(ROOT / "results").as_posix()}, regime) / "training_log.csv", index=False)


def train_regime(cfg: dict, man: pd.DataFrame, regime: str, force: bool = False,
                 resume: bool = True) -> dict:
    tcfg = cfg["train"]
    dcfg = cfg["developmental"]
    seed = int(cfg["seed"])
    init_seed = int(tcfg.get("init_seed_offset", 0)) + seed
    split_name = "train_mixed" if regime == "mixed" else "train_random"
    tr_df = man[man["split"] == split_name].reset_index(drop=True)
    va_df = man[man["split"] == "val"].reset_index(drop=True)
    if tr_df.empty or va_df.empty:
        raise ValueError(f"Missing split {split_name} or val in manifest")
    assert set(tr_df["number"].astype(int)).issubset(set(int(x) for x in dcfg["train_numbers"]))
    assert not (set(tr_df["number"].astype(int)) & set(int(x) for x in dcfg["ood_numbers"]))
    assert not (set(va_df["number"].astype(int)) & set(int(x) for x in dcfg["ood_numbers"]))
    assert not (set(tr_df["image_path"]) & set(va_df["image_path"]))

    ckpt_dir = model_ckpt_dir(cfg, regime)
    rd = run_dir(cfg)
    if force and ckpt_dir.exists():
        for p in ckpt_dir.glob("*.pt"):
            p.unlink()
        for p in ckpt_dir.glob("*.csv"):
            p.unlink()
        for p in ckpt_dir.glob("*.json"):
            p.unlink()

    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    lr = float(tcfg["lr"])
    wd = float(tcfg.get("weight_decay", 1e-4))
    num_workers = int(tcfg.get("num_workers", 0))
    use_amp = bool(tcfg.get("amp", True))
    device = _device(tcfg.get("device", "auto"))
    amp_enabled = use_amp and device.type == "cuda"
    mean, std = IMAGENET
    criterion = _make_loss(tcfg)
    schedule_epochs = _checkpoint_schedule(tcfg, epochs)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = build_scratch_resnet50(init_seed=init_seed).to(device)

    opt_name = str(tcfg.get("optimizer", "adamw")).lower()
    if opt_name == "sgd":
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=float(tcfg.get("momentum", 0.9)), weight_decay=wd)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

    sched_name = str(tcfg.get("scheduler", "cosine")).lower()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)) if sched_name == "cosine" else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    tr_imgs = _preload_images(tr_df["image_path"].tolist(), int(cfg["image_size"]))
    va_imgs = _preload_images(va_df["image_path"].tolist(), int(cfg["image_size"]))
    tr_nums = tr_df["number"].to_numpy(dtype=np.float64)
    va_nums = va_df["number"].to_numpy(dtype=np.float64)
    tr_ds = ScratchTensorDataset(tr_imgs, np.log(tr_nums), tr_nums, mean, std,
                                 augment_flips=bool(tcfg.get("augment_flips", True)))
    tr_eval_ds = ScratchTensorDataset(tr_imgs, np.log(tr_nums), tr_nums, mean, std, augment_flips=False)
    va_ds = ScratchTensorDataset(va_imgs, np.log(va_nums), va_nums, mean, std, augment_flips=False)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed + (11 if regime == "mixed" else 29))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                           pin_memory=(device.type == "cuda"), generator=dl_gen)
    tr_eval_loader = DataLoader(tr_eval_ds, batch_size=max(batch_size, 64), shuffle=False, num_workers=num_workers)
    va_loader = DataLoader(va_ds, batch_size=max(batch_size, 64), shuffle=False, num_workers=num_workers)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    log_rows = []
    resumed = False

    if resume and not force:
        res_path = _find_resume_checkpoint(ckpt_dir)
        if res_path is not None:
            ck = torch.load(res_path, map_location=device, weights_only=False)
            done_ep = int(ck["epoch"])
            net.load_state_dict(ck["model_state_dict"])
            if ck.get("optimizer_state_dict"):
                opt.load_state_dict(ck["optimizer_state_dict"])
            if sched is not None and ck.get("scheduler_state_dict"):
                sched.load_state_dict(ck["scheduler_state_dict"])
            if ck.get("scaler_state_dict"):
                scaler.load_state_dict(ck["scaler_state_dict"])
            log_p = ckpt_dir / "training_log.csv"
            if log_p.exists():
                log_rows = pd.read_csv(log_p).to_dict("records")
                best_rows = [r for r in log_rows if np.isfinite(r.get("val_loss", np.nan))]
                if best_rows:
                    best_r = min(best_rows, key=lambda r: r["val_loss"])
                    best_val_loss = float(best_r["val_loss"])
                    best_epoch = int(best_r["epoch"])
            start_epoch = done_ep + 1
            resumed = True
            if done_ep >= epochs and (ckpt_dir / "best_val.pt").exists():
                print(f"[train] {regime} seed={seed}: already finished ({done_ep}/{epochs} epochs)")
                return dict(regime=regime, seed=seed, epochs=done_ep, best_epoch=best_epoch,
                            best_val_loss=best_val_loss, ckpt_dir=rel(ckpt_dir), resumed=True)

    n_params = sum(p.numel() for p in net.parameters())
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"[train] regime={regime} seed={seed} device={dev_name} amp={amp_enabled} "
          f"params={n_params:,} train={len(tr_df)} val={len(va_df)} start_ep={start_epoch}/{epochs}")

    base_meta = dict(
        arch="resnet50",
        weights_init="random",
        pretrained=False,
        regime=regime,
        seed=seed,
        init_seed=init_seed,
        total_epochs=epochs,
        train_split=split_name,
        val_split="val",
        train_numbers=[int(x) for x in dcfg["train_numbers"]],
        norm_mean=list(mean),
        norm_std=list(std),
        loss_name=str(tcfg.get("loss", "smooth_l1")),
        optimizer_name=opt_name,
        lr=lr,
        batch_size=batch_size,
        config=tcfg,
    )

    if start_epoch == 1 and not resumed:
        tr_p0, tr_t0, tr_l0 = predict_regressor(net, tr_eval_loader, device, criterion)
        va_p0, va_t0, va_l0 = predict_regressor(net, va_loader, device, criterion)
        tr_m0 = regression_metrics(tr_p0, tr_t0)
        va_m0 = regression_metrics(va_p0, va_t0)
        ep0_meta = dict(
            base_meta,
            epoch=0,
            status="epoch_0",
            train_metrics=dict(loss=tr_l0, **tr_m0),
            val_metrics=dict(loss=va_l0, **va_m0),
        )
        _save_checkpoint(ckpt_dir / "epoch_0.pt", net, opt, sched, scaler, ep0_meta)
        _save_checkpoint(ckpt_dir / "last.pt", net, opt, sched, scaler, ep0_meta)
        best_val_loss = va_l0
        best_epoch = 0
        _save_checkpoint(ckpt_dir / "best_val.pt", net, opt, sched, scaler, dict(ep0_meta, status="best_val"))
        row0 = dict(
            seed=seed,
            regime=regime,
            epoch=0,
            lr=opt.param_groups[0]["lr"],
            train_loss=tr_l0,
            val_loss=va_l0,
            train_mae=tr_m0["mae"],
            val_mae=va_m0["mae"],
            val_rmse=va_m0["rmse"],
            val_rel_err=va_m0["rel_err"],
            val_exact_acc=va_m0["exact_acc"],
            val_tol2_acc=va_m0["tol2_acc"],
            val_log_r=va_m0["log_r"],
            val_pearson_r=va_m0["pearson_r"],
            seconds=0.0,
        )
        log_rows.append(row0)
        print(f"  ep 00: train_loss={tr_l0:.4f} val_loss={va_l0:.4f} val_mae={va_m0['mae']:.2f} val_acc={va_m0['exact_acc']:.3f}")

    for ep in range(start_epoch, epochs + 1):
        t0 = time.time()
        net.train()
        running_loss, seen = 0.0, 0
        tr_preds_ep, tr_trues_ep = [], []
        for xb, yb_log, nb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb_log = yb_log.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out = net(xb).squeeze(-1)
                loss = criterion(out, yb_log)
            scaler.scale(loss).backward()
            if float(tcfg.get("grad_clip", 0.0)) > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), float(tcfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            running_loss += float(loss.item()) * len(xb)
            seen += len(xb)
            tr_preds_ep.append(out.detach().float().cpu().numpy())
            tr_trues_ep.append(nb.cpu().numpy())
        cur_lr = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()

        tr_loss = running_loss / max(1, seen)
        tr_m = regression_metrics(np.concatenate(tr_preds_ep), np.concatenate(tr_trues_ep))
        va_p, va_t, va_loss = predict_regressor(net, va_loader, device, criterion)
        va_m = regression_metrics(va_p, va_t)
        sec = round(time.time() - t0, 2)

        row = dict(
            seed=seed,
            regime=regime,
            epoch=ep,
            lr=cur_lr,
            train_loss=tr_loss,
            val_loss=va_loss,
            train_mae=tr_m["mae"],
            val_mae=va_m["mae"],
            val_rmse=va_m["rmse"],
            val_rel_err=va_m["rel_err"],
            val_exact_acc=va_m["exact_acc"],
            val_tol2_acc=va_m["tol2_acc"],
            val_log_r=va_m["log_r"],
            val_pearson_r=va_m["pearson_r"],
            seconds=sec,
        )
        log_rows = [r for r in log_rows if int(r["epoch"]) != ep]
        log_rows.append(row)
        log_rows.sort(key=lambda r: int(r["epoch"]))

        status = "final" if ep == epochs else "intermediate"
        ep_meta = dict(
            base_meta,
            epoch=ep,
            status=status,
            train_metrics=dict(loss=tr_loss, **tr_m),
            val_metrics=dict(loss=va_loss, **va_m),
        )
        _save_checkpoint(ckpt_dir / "last.pt", net, opt, sched, scaler, ep_meta)
        if ep in schedule_epochs:
            _save_checkpoint(ckpt_dir / f"epoch_{ep}.pt", net, opt, sched, scaler, ep_meta)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = ep
            _save_checkpoint(ckpt_dir / "best_val.pt", net, opt, sched, scaler, dict(ep_meta, status="best_val"))

        _save_regime_log(rd, regime, seed, log_rows)
        print(
            f"  ep {ep:02d}/{epochs}: train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
            f"val_mae={va_m['mae']:.2f} val_acc={va_m['exact_acc']:.3f} ({sec:.1f}s)"
        )

    _save_regime_log(rd, regime, seed, log_rows)
    summary = dict(
        regime=regime,
        seed=seed,
        epochs=epochs,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        device=dev_name,
        ckpt_dir=rel(ckpt_dir),
    )
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def train_developmental(cfg: dict, man: pd.DataFrame, force: bool = False,
                        regimes: list[str] | None = None, resume: bool = True) -> list[dict]:
    want = regimes or list(cfg["developmental"].get("regimes", ["mixed", "random_only"]))
    summaries = []
    for reg in want:
        summaries.append(train_regime(cfg, man, reg, force=force, resume=resume))
    return summaries
