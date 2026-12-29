"""CNN track (PyTorch, CPU-first): a compact scratch CNN baseline and MobileNetV3-Small
transfer learning (ImageNet weights; frozen-backbone head training, then fine-tuning
of the last feature blocks).

Protocol: class-weighted cross-entropy, AdamW + cosine LR, early stopping and
checkpoint selection on VALIDATION loss, temperature scaling fitted on VALIDATION
logits, abstention threshold chosen on VALIDATION; the TEST split is only scored.

Augmentation (train only) is photometric: brightness/contrast jitter. Rotations,
rescaling and flips are deliberately excluded: in this dataset "fake" IS a 30-degree
rotation or a 0.8x rescale, so geometric augmentation would create label noise.

Run: python -m ml.train_cnn [--models scratch_cnn mobilenet_v3_small_transfer]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.transforms import v2 as T

from ml import config
from ml import evaluate as ev
from ml.preprocessing import prepare

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DISPLAY = {"scratch_cnn": "Scratch CNN (4 conv blocks)", "mobilenet_v3_small_transfer": "MobileNetV3-Small (transfer learning)"}
INPUT_SIZE = {"scratch_cnn": 128, "mobilenet_v3_small_transfer": 224}


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def to_input(canvas_rgb: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(canvas_rgb)).permute(2, 0, 1).float().div(255)
    return (x - MEAN) / STD


class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))


def build(arch: str, pretrained: bool = False) -> nn.Module:
    if arch == "scratch_cnn":
        return ScratchCNN()
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v3_small(weights=weights)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m


def gradcam_layer(model: nn.Module) -> nn.Module:
    return model.features[-1]


class Embedder:
    """Frozen ImageNet MobileNetV3-Small features (576-d, L2-normalised) for the input gate.
    Never fine-tuned: it measures how unlike training logos an input is, not fakeness."""

    def __init__(self, state_dict: dict | None = None):
        m = models.mobilenet_v3_small(weights=None if state_dict else models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.net = nn.Sequential(m.features, m.avgpool, nn.Flatten()).eval()
        if state_dict:
            self.net.load_state_dict(state_dict)
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, canvases_224: list[np.ndarray]) -> np.ndarray:
        out = [F.normalize(self.net(torch.stack([to_input(c) for c in canvases_224[i : i + 64]])), dim=1) for i in range(0, len(canvases_224), 64)]
        return torch.cat(out).numpy()


class LogoDataset(torch.utils.data.Dataset):
    def __init__(self, frame: pd.DataFrame, size: int, augment: bool = False):
        self.images = [prepare((config.DATASET_DIR / p).read_bytes(), size=size)[1] for p in frame["rel_path"]]
        self.y = torch.tensor((frame["label"] == "fake").astype(int).to_numpy())
        self.jitter = T.ColorJitter(brightness=0.15, contrast=0.15) if augment else None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1)
        if self.jitter is not None:
            x = self.jitter(x)
        return (x.float().div(255) - MEAN) / STD, self.y[i]


def _set_mode(model: nn.Module, trainable: list[nn.Module]) -> None:
    """Frozen parts stay in eval mode so BatchNorm statistics are not overwritten."""
    model.eval()
    for m in trainable:
        m.train()


def run_epoch(model, loader, loss_fn, opt=None, trainable=None):
    if opt is not None:
        _set_mode(model, trainable)
    else:
        model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            logits = model(x)
            loss = loss_fn(logits, y)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total / n, correct / n


def fit_stage(model, stage, trainable, train_dl, val_dl, loss_fn, lr, epochs, patience, history):
    params = [p for m in trainable for p in m.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, since = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        t = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, opt, trainable)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn)
        history.append({"stage": stage, "epoch": len(history) + 1, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                        "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4), "lr": opt.param_groups[0]["lr"], "seconds": round(time.perf_counter() - t, 1)})
        print(f"  [{stage}] epoch {len(history):2d} train {tr_loss:.4f}/{tr_acc:.3f} val {va_loss:.4f}/{va_acc:.3f} ({history[-1]['seconds']}s)", flush=True)
        sched.step()
        if va_loss < best - 1e-4:
            best, best_state, since = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= patience:
                print(f"  [{stage}] early stop (patience {patience})", flush=True)
                break
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def logits_of(model, loader) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x))
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, bool]:
    """T minimising validation NLL; bounded search on log T in [0.05, 20] (NLL is convex
    in 1/T). Returns (T, hit_bound) so a degenerate optimum is visible in the report."""
    from scipy.optimize import minimize_scalar

    lo, hi = np.log(0.05), np.log(20.0)
    res = minimize_scalar(lambda lt: F.cross_entropy(logits / float(np.exp(lt)), y).item(), bounds=(lo, hi), method="bounded")
    return round(float(np.exp(res.x)), 4), bool(min(res.x - lo, hi - res.x) < 1e-3)


def finalize(model_id: str, model: nn.Module, frames: dict, *, size: int, arch: str, history: list, training: dict, train_s: float, trained_utc: str) -> dict:
    """Calibrate on validation, save the checkpoint, score validation and test, write the report."""
    for p in model.parameters():
        p.requires_grad_(False)
    val_logits, yv = logits_of(model, torch.utils.data.DataLoader(LogoDataset(frames["val"], size), batch_size=64))
    test_logits, yt = logits_of(model, torch.utils.data.DataLoader(LogoDataset(frames["test"], size), batch_size=64))
    temperature, at_bound = fit_temperature(val_logits, yv)
    p_val = F.softmax(val_logits / temperature, 1)[:, 1].numpy()
    p_test = F.softmax(test_logits / temperature, 1)[:, 1].numpy()
    p_val_raw = F.softmax(val_logits, 1)[:, 1].numpy()
    artifact = config.MODELS_DIR / f"cnn_{model_id}.pt"
    torch.save({"state_dict": model.state_dict(), "arch": arch, "model_id": model_id, "input_size": size, "temperature": temperature,
                "mean": MEAN.flatten().tolist(), "std": STD.flatten().tolist(), "classes": list(config.CLASSES)}, artifact)
    sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    sample = [(config.DATASET_DIR / p).read_bytes() for p in frames["val"]["rel_path"][:30]]

    @torch.no_grad()
    def infer_one(b):
        return F.softmax(model(to_input(prepare(b, size=size)[1])[None]) / temperature, 1)

    yv_np, yt_np = yv.numpy(), yt.numpy()
    report = {
        "model_id": model_id,
        "display_name": DISPLAY[model_id],
        "family": "transfer" if arch == "mobilenet_v3_small" else "cnn",
        "status": "trained",
        "trained_utc": trained_utc,
        "evaluated_utc": ev.now_utc(),
        "version": f"{model_id}-{time.strftime('%Y%m%d')}-{sha[:8]}",
        "artifact": artifact.name,
        "artifact_sha256": sha,
        "dataset_id": config.DATASET_ID,
        "input": f"letterboxed {size}px RGB, ImageNet mean/std normalisation",
        "architecture": arch,
        "pretrained": "torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1" if arch != "scratch_cnn" else None,
        "training": training,
        "history": history,
        "temperature": temperature,
        "temperature_at_search_bound": at_bound,
        "calibration": "temperature scaling: T minimising validation NLL (bounded search on log T in [0.05, 20])",
        "confidence_is_calibrated": True,
        "validation_brier_before_temperature": round(float(np.mean((p_val_raw - yv_np) ** 2)), 4),
        "train_time_s": round(train_s, 1),
        "latency_ms": ev.latency_ms(infer_one, sample),
        "model_size_kb": round(artifact.stat().st_size / 1024, 1),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "peak_rss_mb": ev.peak_rss_mb(),
        "environment": ev.environment(),
    } | ev.standard_report(yv_np, p_val, frames["val"], yt_np, p_test, frames["test"])
    preds = pd.concat([f[["image_id", "group_id"]].assign(split=s, y_true=y, p_fake=p) for f, s, y, p in ((frames["val"], "val", yv_np, p_val), (frames["test"], "test", yt_np, p_test))])
    ev.save_model_report(report, preds)
    print(f"{model_id}: val_f1={report['validation']['macro_f1']:.4f} test_f1={report['test']['macro_f1']:.4f} "
          f"test_acc={report['test']['accuracy']:.4f} T={temperature}{' (at bound)' if at_bound else ''} tau={report['abstention']['tau']} ({train_s:.0f}s)", flush=True)
    return report


def train_model(model_id: str, frames: dict, args) -> dict | None:
    seed_everything()
    size = INPUT_SIZE[model_id]
    if model_id == "mobilenet_v3_small_transfer":
        try:
            model = build("mobilenet_v3_small", pretrained=True)
        except Exception as exc:  # offline / blocked download: never fake a transfer model
            print(f"pretrained weights unavailable ({exc}); {model_id} NOT TRAINED", flush=True)
            return {"model_id": model_id, "status": "not_trained", "reason": f"pretrained weights unavailable: {type(exc).__name__}"}
        stages = [("head", [model.classifier], args.lr_head, args.epochs_head), ("finetune", [model.features[-3:], model.classifier], args.lr_finetune, args.epochs_finetune)]
    else:
        model = build("scratch_cnn")
        stages = [("scratch", [model], args.lr_scratch, args.epochs_scratch)]
    trained_utc = ev.now_utc()
    t0 = time.perf_counter()
    train_ds = LogoDataset(frames["train"], size, augment=True)
    g = torch.Generator().manual_seed(config.SEED)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    val_dl = torch.utils.data.DataLoader(LogoDataset(frames["val"], size), batch_size=64)
    counts = torch.bincount(train_ds.y, minlength=2).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))
    history: list[dict] = []
    for stage, trainable, lr, epochs in stages:
        fit_stage(model, stage, trainable, train_dl, val_dl, loss_fn, lr, epochs, args.patience, history)
    training = {
        "stages": [{"name": s, "trainable": [type(m).__name__ for m in tm], "lr": lr, "max_epochs": e} for s, tm, lr, e in stages],
        "optimizer": "AdamW(weight_decay=1e-4) + cosine annealing per stage",
        "loss": "cross-entropy with inverse-frequency class weights " + str([round(float(w), 3) for w in loss_fn.weight]),
        "batch_size": args.batch_size,
        "early_stopping": f"validation loss, patience {args.patience}; best checkpoint restored",
        "augmentation": "train only: ColorJitter(brightness=0.15, contrast=0.15); no geometric transforms (they define the fake class)",
        "device": "cpu",
        "seed": config.SEED,
    }
    arch = "scratch_cnn" if model_id == "scratch_cnn" else "mobilenet_v3_small"
    return finalize(model_id, model, frames, size=size, arch=arch, history=history, training=training, train_s=time.perf_counter() - t0, trained_utc=trained_utc)


def reevaluate(model_id: str, frames: dict) -> dict:
    """Re-calibrate and re-score a saved checkpoint without retraining (keeps its history)."""
    old = json.loads((ev.MODEL_REPORTS / f"{model_id}.json").read_text())
    ckpt = torch.load(config.MODELS_DIR / f"cnn_{model_id}.pt", map_location="cpu", weights_only=True)
    model = build(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return finalize(model_id, model, frames, size=ckpt["input_size"], arch=ckpt["arch"], history=old["history"], training=old["training"],
                    train_s=old["train_time_s"], trained_utc=old["trained_utc"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["scratch_cnn", "mobilenet_v3_small_transfer"])
    ap.add_argument("--evaluate-only", action="store_true", help="re-calibrate and re-score saved checkpoints; no training")
    ap.add_argument("--epochs-scratch", type=int, default=40)
    ap.add_argument("--epochs-head", type=int, default=10)
    ap.add_argument("--epochs-finetune", type=int, default=20)
    ap.add_argument("--lr-scratch", type=float, default=1e-3)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = library default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    split = pd.read_csv(config.SPLIT_CSV)
    frames = {s: split[split.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for model_id in args.models:
        print(f"== {model_id} ==", flush=True)
        r = reevaluate(model_id, frames) if args.evaluate_only else train_model(model_id, frames, args)
        status[model_id] = r["status"] if r else "failed"
        if r and r["status"] != "trained":
            (config.REPORTS_DIR / f"{model_id}_status.json").write_text(json.dumps(r, indent=2))
    print(status)


if __name__ == "__main__":
    main()
