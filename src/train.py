"""Train the CNN.

    python -m src.train --experiments     short comparison runs (validation only)
    python -m src.train                   full training of the best setting,
                                          calibration, then one test evaluation

Overfitting defences: dropout, weight decay, random crops of time/frequency
(SpecAugment), mixup, and early stopping on validation performance.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
from src.cnn_model import GenreCNN, load_checkpoint
from src.evaluate import aggregate_by_track, evaluate
from src.utils import load_json, save_json, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = {"channels": (16, 32, 64, 128), "dropout": 0.3, "lr": 2e-3,
        "batch_size": 64, "weight_decay": 1e-2}
EXPERIMENTS = {
    "base": {},
    "shallower_3_blocks": {"channels": (16, 32, 64)},
    "wider": {"channels": (24, 48, 96, 192)},
    "lr_5e-4": {"lr": 5e-4},
    "batch_32": {"batch_size": 32},
    "more_dropout": {"dropout": 0.5},
}


def load_data():
    mels = np.load(config.PROCESSED_DIR / "mels.npy", mmap_mode="r")
    table = pd.read_csv(config.PROCESSED_DIR / "segments.csv",
                        usecols=["file", "genre", "split"])
    data = {}
    for split in ("train", "val", "test"):
        idx = np.where(table.split == split)[0]
        data[split] = (
            torch.from_numpy(np.asarray(mels[idx], dtype=np.float32)).unsqueeze(1),
            torch.tensor([config.GENRES.index(g) for g in table.genre.iloc[idx]]),
            table.file.to_numpy()[idx],
        )
    return data


def augment(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    n_mels, n_frames = x.shape[2], x.shape[3]
    for i in range(len(x)):
        x[i] = torch.roll(x[i], int(torch.randint(n_frames, (1,))), dims=2)
        f = int(torch.randint(0, 20, (1,)))
        f0 = int(torch.randint(0, n_mels - f, (1,)))
        x[i, :, f0:f0 + f, :] = 0
        t = int(torch.randint(0, 24, (1,)))
        t0 = int(torch.randint(0, n_frames - t, (1,)))
        x[i, :, :, t0:t0 + t] = 0
    return x


@torch.no_grad()
def predict_logits(model, x, batch=256):
    model.eval()
    return torch.cat([model(x[i:i + batch].to(DEVICE)).cpu() for i in range(0, len(x), batch)])


def fit(params: dict, data, epochs: int, patience: int, checkpoint=None):
    set_seed(config.SEED)
    p = {**BASE, **params}
    x, y, _ = data["train"]
    vx, vy, vfiles = data["val"]
    model = GenreCNN(len(config.GENRES), p["channels"], p["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, p["lr"], epochs=epochs, steps_per_epoch=len(x) // p["batch_size"])
    history, best, wait = [], (-1.0, -1e9), 0
    for epoch in range(1, epochs + 1):
        start, total, correct, seen = time.time(), 0.0, 0.0, 0
        model.train()
        order = torch.randperm(len(x))
        for step in range(len(x) // p["batch_size"]):
            idx = order[step * p["batch_size"]:(step + 1) * p["batch_size"]]
            xb, yb = augment(x[idx]).to(DEVICE), y[idx].to(DEVICE)
            lam = float(np.random.beta(0.3, 0.3))       # mixup
            perm = torch.randperm(len(xb), device=DEVICE)
            logits = model(lam * xb + (1 - lam) * xb[perm])
            loss = lam * F.cross_entropy(logits, yb) + (1 - lam) * F.cross_entropy(logits, yb[perm])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
            correct += float((logits.argmax(1) == (yb if lam >= 0.5 else yb[perm])).sum())
            seen += len(xb)
        vlogits = predict_logits(model, vx)
        vloss = float(F.cross_entropy(vlogits, vy))
        val = evaluate(vlogits.softmax(1).numpy(), vfiles, vy.numpy())
        history.append({"epoch": epoch, "train_loss": total / seen,
                        "train_accuracy_augmented": correct / seen, "val_loss": vloss,
                        "val_segment_accuracy": val["segment_accuracy"],
                        "val_track_accuracy": val["track_accuracy"]})
        print(f"epoch {epoch:2d} loss {total / seen:.3f} val_loss {vloss:.3f} "
              f"val_seg {val['segment_accuracy']:.3f} val_track {val['track_accuracy']:.3f} "
              f"({time.time() - start:.0f}s)", flush=True)
        score = (val["track_accuracy"], -vloss)
        if score > best:
            best, wait = score, 0
            best_epoch = epoch
            if checkpoint:
                torch.save({"state_dict": model.state_dict(), "model_config": model.config,
                            "train_params": {**p, "channels": list(p["channels"])},
                            "epoch": epoch}, checkpoint)
        else:
            wait += 1
            if wait >= patience:
                break
    return {"params": {**p, "channels": list(p["channels"])}, "history": history,
            "best_epoch": best_epoch, "best_val_track_accuracy": best[0],
            "best_val_loss": -best[1]}


def expected_calibration_error(probs, y, bins=10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    error = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            error += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(error)


@torch.no_grad()
def embeddings(model, x, batch=256):
    e = torch.cat([model.embed(x[i:i + batch].to(DEVICE)).cpu() for i in range(0, len(x), batch)])
    return F.normalize(e, dim=1)


def similarity_to_train(e, bank, k=10):
    return (e @ bank.T).topk(k, dim=1).values.mean(1)


def finalize(data, history_info):
    path = config.CHECKPOINTS_DIR / "cnn_best.pt"
    model, ckpt = load_checkpoint(path, DEVICE)
    vx, vy, vfiles = data["val"]
    vlogits = predict_logits(model, vx)

    # calibrate at the level the app reports: a whole track
    def track_probs(logits, files, y, t):
        return aggregate_by_track((logits / t).softmax(1).numpy(), files, y.numpy())

    temps = np.linspace(0.2, 5.0, 481)
    nll = []
    for t in temps:
        tp, tl, _ = track_probs(vlogits, vfiles, vy, t)
        nll.append(-np.log(tp[np.arange(len(tl)), tl] + 1e-12).mean())
    temperature = float(temps[int(np.argmin(nll))])

    # "does this resemble anything we trained on?" reference for the app
    bank = embeddings(model, data["train"][0])
    vsim = similarity_to_train(embeddings(model, vx), bank)
    per_track = [float(vsim[torch.from_numpy(vfiles == f)].mean()) for f in np.unique(vfiles)]
    ckpt.update(temperature=temperature, ood_bank=bank.half(),
                ood_threshold=float(np.percentile(per_track, 5)))
    torch.save(ckpt, path)

    metrics = {**history_info, "temperature": temperature,
               "parameters": sum(p.numel() for p in model.parameters()), "device": DEVICE}
    for split in ("train", "val", "test"):
        x, y, files = data[split]
        logits = predict_logits(model, x)
        metrics[split] = evaluate((logits / temperature).softmax(1).numpy(), files, y.numpy())
        if split == "test":
            for name, t in (("test_ece_uncalibrated", 1.0), ("test_ece_calibrated", temperature)):
                tp, tl, _ = track_probs(logits, files, y, t)
                metrics[name] = expected_calibration_error(tp, tl)
    save_json(metrics, config.REPORTS_DIR / "cnn_metrics.json")
    for split in ("train", "val", "test"):
        print(f"{split:5s} track accuracy {metrics[split]['track_accuracy']:.3f} "
              f"macro F1 {metrics[split]['macro_f1']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config.CHECKPOINTS_DIR.mkdir(exist_ok=True)
    data = load_data()
    exp_path = config.REPORTS_DIR / "cnn_experiments.json"

    if args.experiments:
        results = {}
        for name, params in EXPERIMENTS.items():
            print(f"=== {name}", flush=True)
            results[name] = fit(params, data, epochs=12, patience=12)
            save_json(results, exp_path)
        return

    chosen, params = "base", {}
    if exp_path.exists():
        results = load_json(exp_path)
        chosen = max(results, key=lambda n: (results[n]["best_val_track_accuracy"],
                                             -results[n]["best_val_loss"]))
        params = EXPERIMENTS[chosen]
    print(f"Full training with setting: {chosen}", flush=True)
    info = fit(params, data, args.epochs, patience=12,
               checkpoint=config.CHECKPOINTS_DIR / "cnn_best.pt")
    finalize(data, {"setting": chosen, **info})


if __name__ == "__main__":
    main()
