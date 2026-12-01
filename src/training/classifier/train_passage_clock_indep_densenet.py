"""Independent PassageClock (DenseNet-121) - an evaluation-only judge.

Why this exists
---------------
PassageClock v3.5 (ConvNeXt-Small) produced the pseudo-passage labels that LDM v16 Stage 2
was trained on (src/training/ldm/compute_neutral_masked_ages.py). Re-using v3.5 to score v16
outputs is therefore circular. This script trains a second clock that is independent of
v3.5 on every axis we control:

  * backbone family : DenseNet-121 (timm densenet121.ra_in1k) instead of ConvNeXt-Small
  * held-out donor  : hFB13 instead of hFB14
  * selection data  : fibroblast held-out donor ONLY (no MSC val crops, unlike v3.5)
  * objective       : passage regression only (no phase head loss)
  * seed            : 7

It never sees an MSC image and its outputs were never used to train any generator.
The checkpoint format is compatible with models.classifier.passage_clock.load_passage_clock.
"""

import os
import sys
import copy
import math
import time
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from models.classifier.passage_clock import PassageClock, PASSAGE_MIN, PASSAGE_SPAN, IMNET_MEAN, IMNET_STD
from src.training.classifier.train_classifier_v3_5_convnext import (
    seed_everything,
    preload_grayscale_cache,
    gpu_augment_batch,
    gpu_eval_prep,
)

MODEL_NAME = "densenet121.ra_in1k"


@torch.no_grad()
def eval_donor(model, buf, passages, img_size, mean_t, std_t, bs=96):
    model.eval()
    preds = []
    for i in range(0, len(buf), bs):
        xb = gpu_eval_prep(buf[i:i + bs].to(mean_t.device), img_size, mean_t, std_t)
        age, _ = model(xb)
        preds.append(age.float().cpu().numpy())
    pred_p = np.concatenate(preds) * PASSAGE_SPAN + PASSAGE_MIN
    return {
        "rho": float(spearmanr(passages, pred_p).correlation),
        "pearson": float(pearsonr(passages, pred_p).statistic),
        "mae": float(np.mean(np.abs(passages - pred_p))),
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--val_donor", default="hFB13")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--bb_lr", type=float, default=1e-4)
    p.add_argument("--head_lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_path", default=os.path.join(root_dir, "checkpoints", "classifier", "passage_clock_indep_densenet121.pth"))
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tiles = os.path.join(root_dir, "deneme", "processed_tiles")
    df = pd.read_csv(os.path.join(tiles, "metadata.csv"))
    tr_df = df[df["donor"] != args.val_donor].reset_index(drop=True)
    va_df = df[df["donor"] == args.val_donor].reset_index(drop=True)
    print(f"Train: {len(tr_df)} tiles / {tr_df['donor'].nunique()} donors | Val donor {args.val_donor}: {len(va_df)} tiles")

    cache_pt = os.path.join(root_dir, "scratch", f"picard_indep_cache_{args.val_donor}_288.pt")
    if os.path.exists(cache_pt):
        bundle = torch.load(cache_pt, map_location="cpu", weights_only=False)
        tr_buf, va_buf = bundle["tr_buf"], bundle["va_buf"]
    else:
        print("Caching grayscale tiles...")
        tr_buf = preload_grayscale_cache([os.path.join(tiles, "images", f) for f in tr_df["tile_filename"]])
        va_buf = preload_grayscale_cache([os.path.join(tiles, "images", f) for f in va_df["tile_filename"]])
        torch.save({"tr_buf": tr_buf, "va_buf": va_buf}, cache_pt)

    tr_age = torch.tensor(((tr_df["passage"].values - PASSAGE_MIN) / PASSAGE_SPAN).astype(np.float32), device=device)
    va_pas = va_df["passage"].values.astype(np.float32)
    if device == "cuda":
        tr_buf = tr_buf.pin_memory()

    mean_t = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)

    model = PassageClock(model_name=MODEL_NAME, pretrained=True, head_dropout=0.3, img_size=args.img_size).to(device)
    ema = copy.deepcopy(model).eval()
    head = list(model.shared_head.parameters()) + list(model.age_head.parameters()) + list(model.phase_head.parameters())
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": args.bb_lr},
                             {"params": head, "lr": args.head_lr}], weight_decay=args.weight_decay)
    n = len(tr_buf)
    spe = math.ceil(n / args.batch_size)
    total = args.epochs * spe

    def lr_lambda(step):
        if step < spe:
            return (step + 1) / spe
        prog = (step - spe) / max(1, total - spe)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.SmoothL1Loss(beta=0.03)

    best, bad, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n)
        run = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = gpu_augment_batch(tr_buf[idx].to(device, non_blocking=True), args.img_size, mean_t, std_t)
            yb = tr_age[idx.to(device)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                pred, _ = model(xb)
                loss = crit(pred.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema_decay).add_(pm.detach(), alpha=1 - args.ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            run += float(loss.item())

        m = eval_donor(ema, va_buf, va_pas, args.img_size, mean_t, std_t)
        history.append({"epoch": epoch, "train_loss": run / spe, **m, "time_s": time.time() - t0})
        tag = ""
        if m["rho"] > best:
            best, bad = m["rho"], 0
            torch.save({
                "epoch": epoch, "source": "ema", "model_name": MODEL_NAME, "img_size": args.img_size,
                "head_dropout": 0.3, "passage_min": PASSAGE_MIN, "passage_span": PASSAGE_SPAN,
                "val_donor": args.val_donor, "val_rho": m["rho"], "val_mae": m["mae"],
                "selection": "fibroblast held-out donor Spearman only (no MSC data)",
                "model_state_dict": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "args": vars(args),
            }, args.save_path)
            tag = " [BEST]"
        else:
            bad += 1
        print(f"Ep {epoch:02d} loss={run / spe:.4f} | {args.val_donor} rho={m['rho']:.4f} r={m['pearson']:.4f} "
              f"MAE={m['mae']:.2f}P | {time.time() - t0:.0f}s{tag}", flush=True)
        if bad >= args.patience:
            print("Early stop.")
            break

    out_csv = os.path.join(root_dir, "results", "classifier", "passage_clock_indep_densenet121_history.csv")
    pd.DataFrame(history).to_csv(out_csv, index=False)
    print(f"Best {args.val_donor} rho={best:.4f} -> {args.save_path}")


if __name__ == "__main__":
    main()
