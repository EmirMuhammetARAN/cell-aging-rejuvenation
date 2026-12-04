# -*- coding: utf-8 -*-
"""
Validation-Split Epoch Sweep for LDM v12 & LDM v16 Stage 2 MSC (processed_v5/val)
----------------------------------------------------------------------------------
Evaluates saved training checkpoints on the untouched validation split (N = 346:
217 young, 129 senescent) using identical Dual-Judge (ResNet-18 v2.5 + PassageClock
v3.5) and Target Inception FID metrics as the GAN validation sweeps.
Resumable per checkpoint; FP32, batch_size=8, 100 DDIM steps, EMA weights for BOTH families,
and the v16 target passages given on the command line (val-selected, src/benchmark_config.py).
Generated images are KEPT under <out>/images/<family>_epoch_<ep>/{aging,reju} because the
selection needs their Inception features for the jackknife SE.
Selection rule is the shared 1-SE rule of src/evaluation/selection_1se.py (identical for all four
models); the old min-FID choice is stored as best_epoch_0se for the sensitivity table.
"""

import argparse
import csv
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_fid import fid_score
from torchvision import transforms

os.environ["PYTHONIOENCODING"] = "utf-8"

BASE_DIR = Path(__file__).resolve().parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from models.ldm.model_lpips import CellLDM
from models.ldm.model_v16 import CELL_MSC, CellLDM_v16
from src.evaluation import selection_1se as S1
from models.ldm.vae_decoder import apply_benchmark_decoder
from src import benchmark_config as BC
from src.utils.image_io import save_jpeg

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

V12_CHECKPOINTS = [
    (50, "checkpoint_v12_v5_data_epoch_50.pt"),
    (100, "checkpoint_v12_v5_data_epoch_100.pt"),
    (150, "checkpoint_v12_v5_data_epoch_150.pt"),
    (200, "checkpoint_v12_v5_data_epoch_200.pt"),
    (250, "checkpoint_v12_v5_data_epoch_250.pt"),
    (275, "checkpoint_v12_v5_data_lpips_epoch_25.pt"),
    (300, "checkpoint_v12_v5_data_lpips_epoch_50.pt"),
]

# No-prior ablation (v16 Stage 2 trained from scratch, same recipe/labels; 12.12): same epoch grid as v16.
V16_NOPRIOR_CHECKPOINTS = [(ep, f"checkpoint_v16_stage2_msc_noprior_epoch_{ep}.pt")
                           for ep in [15, 30, 45, 60, 75, 90, 105, 120, 135, 150]]
FAMILIES = ("ldm_v12", "ldm_v16", "ldm_v16_noprior")

V16_CHECKPOINTS = [
    (ep, f"checkpoint_v16_stage2_msc_epoch_{ep}.pt")
    for ep in [15, 30, 45, 60, 75, 90, 105, 120, 135, 150]
]


def set_seed(seed: int = 2026):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_v12_ckpt(ckpt_path: Path, device: str) -> CellLDM:
    model = CellLDM(num_classes=2).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_key = "ema_unet_state_dict" if "ema_unet_state_dict" in ckpt else "unet_state_dict"
    sd = ckpt[state_key]
    if "class_embedding.weight" in sd and sd["class_embedding.weight"].shape[0] == 2:
        w = sd["class_embedding.weight"]
        sd["class_embedding.weight"] = torch.cat([w, torch.zeros(1, w.shape[1], device=w.device)], dim=0)
    model.unet.load_state_dict(sd)
    apply_benchmark_decoder(model.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    model.vae.enable_slicing()
    model.eval()
    del ckpt
    gc.collect()
    return model


def load_v16_ckpt(ckpt_path: Path, device: str) -> CellLDM_v16:
    model = CellLDM_v16().to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dicts(ckpt)
    apply_benchmark_decoder(model.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    model.vae.enable_slicing()
    model.eval()
    del ckpt
    gc.collect()
    return model


def evaluate_checkpoint(
    family: str,
    epoch: int,
    ckpt_path: Path,
    young_dir: Path,
    senes_dir: Path,
    young_files: list[str],
    senes_files: list[str],
    real_y_p: float,
    real_s_p: float,
    classifier: Classifier,
    clock_model,
    clock_meta: dict,
    tmp_root: Path,
    device: str,
    bs: int,
    seed: int,
) -> dict:
    t0 = time.time()
    set_seed(seed)
    model = load_v12_ckpt(ckpt_path, device) if family == "ldm_v12" else load_v16_ckpt(ckpt_path, device)

    ldm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    cls_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    cls_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    metrics = {"model": family, "epoch": epoch, "ckpt": ckpt_path.name,
               "jpeg_quality": BC.OUTPUT_JPEG_QUALITY, "decoder": BC.VAE_DECODER}

    for task, src_dir, files, cls_tgt, strength, cfg, v12_lbl, v16_p, ref_dir, in_p_mean in [
        ("aging", young_dir, young_files, 0, 0.75, 4.0, 1, V16_TARGETS["aging"], senes_dir, real_y_p),
        ("reju", senes_dir, senes_files, 1, 0.65, 3.5, 0, V16_TARGETS["reju"], young_dir, real_s_p),
    ]:
        out_dir = tmp_root / f"{family}_epoch_{epoch}" / task
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        correct = 0
        confs = []
        passages = []

        for start in range(0, len(files), bs):
            batch_fns = files[start : start + bs]
            x_in = torch.stack([ldm_tf(Image.open(src_dir / fn).convert("RGB")) for fn in batch_fns]).to(device)
            b = len(batch_fns)

            with torch.inference_mode():
                if family == "ldm_v12":
                    lbl = torch.full((b,), v12_lbl, dtype=torch.long, device=device)
                    out_01 = model.translate(x_in, target_labels=lbl, strength=strength, num_steps=100, use_ema=True, guidance_scale=cfg)
                else:
                    pt = torch.full((b,), v16_p, dtype=torch.float32, device=device)
                    ct = torch.full((b,), CELL_MSC, dtype=torch.long, device=device)
                    out_01 = model.translate(x_in, target_passage=pt, cell_type=ct, strength=strength, num_steps=100, use_ema=True, guidance_scale=cfg)

            out_f32 = out_01.float().clamp(0.0, 1.0)
            for idx, fn in enumerate(batch_fns):
                save_jpeg(out_f32[idx].cpu(), out_dir / fn, BC.OUTPUT_JPEG_QUALITY)
            # Score the SAVED files, like the GAN sweeps, the v16 target sweep and the test scoring do (12.26; before,
            # this LDM sweep scored the in-memory tensor while FID used the saved JPEGs).
            del out_01, out_f32
            out_f32 = torch.stack([transforms.ToTensor()(Image.open(out_dir / fn).convert("RGB"))
                                   for fn in batch_fns]).to(device)

            with torch.inference_mode():
                logits = classifier((out_f32 - cls_mean) / cls_std)
                probs = F.softmax(logits, dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()
                correct += int(np.sum(preds == cls_tgt))
                confs.extend((probs[:, cls_tgt].cpu().numpy() * 100.0).tolist())

            p_batch = predict_passages(clock_model, out_f32.cpu(), device=device, bs=48, meta=clock_meta)
            passages.extend(p_batch.tolist())

        fid_val = float(fid_score.calculate_fid_given_paths([str(out_dir), str(ref_dir)], batch_size=32, device=device,
                                                            dims=2048, num_workers=0))

        acc = (correct / len(files)) * 100.0
        mean_p = float(np.mean(passages))
        metrics[f"{task}_acc"] = acc
        metrics[f"{task}_conf"] = float(np.mean(confs))
        metrics[f"{task}_fid"] = fid_val
        metrics[f"{task}_mean_passage"] = mean_p
        metrics[f"{task}_delta_p"] = mean_p - in_p_mean

    n_ag, n_rj = len(young_files), len(senes_files)
    metrics["overall_acc"] = (metrics["aging_acc"] * n_ag + metrics["reju_acc"] * n_rj) / (n_ag + n_rj)
    metrics["mean_fid"] = 0.5 * (metrics["aging_fid"] + metrics["reju_fid"])
    metrics["elapsed_s"] = round(time.time() - t0, 1)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


V16_TARGETS = {"aging": 14.5, "reju": 3.5}  # overridden by --v16_aging_p / --v16_rejuv_p

def select_best_0se(records: list[dict], family: str):
    ok = [r for r in records if r["model"] == family and r["overall_acc"] >= 75.0
          and min(r["aging_acc"], r["reju_acc"]) >= 60.0]
    return min(ok, key=lambda r: r["mean_fid"])["epoch"] if ok else None


def save_results(out_dir: Path, records: list[dict], real_y_p: float, real_s_p: float):
    payload = {
        "split": "val",
        "selection_rule": S1.rule_text("epoch"),
        "v16_target_passages": dict(V16_TARGETS),
        "best_epoch": {fam: None for fam in FAMILIES},  # filled by the 1-SE step at the end
        "best_epoch_0se": {fam: select_best_0se(records, fam) for fam in FAMILIES},
        "jpeg_quality": BC.OUTPUT_JPEG_QUALITY, "decoder": BC.VAE_DECODER,
        "real_input_passages": {"young_mean_p": real_y_p, "senescent_mean_p": real_s_p},
        "results": sorted(records, key=lambda r: (r["model"], r["epoch"])),
    }
    (out_dir / "ldm_val_sweep_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "ldm_val_sweep_metrics.csv"
    if records:
        cols = list(payload["results"][0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(payload["results"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--families", nargs="+", default=["ldm_v12", "ldm_v16"])
    parser.add_argument("--v16_aging_p", type=float, default=14.5)
    parser.add_argument("--v16_rejuv_p", type=float, default=3.5)
    parser.add_argument("--out_name", default="ldm_val_sweep_matched")
    parser.add_argument("--smoke", action="store_true",
                        help="VRAM check: one batch of the first requested family's first checkpoint (scratch output)")
    args = parser.parse_args()
    V16_TARGETS.update(aging=args.v16_aging_p, reju=args.v16_rejuv_p)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = BASE_DIR / "results" / "generated" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = out_dir / "images"

    young_dir = BASE_DIR / "data" / "processed_v5" / "val" / "young"
    senes_dir = BASE_DIR / "data" / "processed_v5" / "val" / "senescent"
    young_files = sorted(f for f in os.listdir(young_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    senes_files = sorted(f for f in os.listdir(senes_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))

    classifier = Classifier(output_size=2).to(device)
    classifier.load_state_dict(torch.load(BASE_DIR / "checkpoints" / "classifier" / "classifier_v2_5_resnet.pth", map_location=device, weights_only=True))
    classifier.eval()
    clock_model, clock_meta = load_passage_clock(get_default_v3_5_ckpt(str(BASE_DIR)), device=device)

    y_imgs = torch.stack([transforms.ToTensor()(Image.open(young_dir / fn).convert("RGB")) for fn in young_files])
    s_imgs = torch.stack([transforms.ToTensor()(Image.open(senes_dir / fn).convert("RGB")) for fn in senes_files])
    real_y_p = float(np.mean(predict_passages(clock_model, y_imgs, device=device, bs=48, meta=clock_meta)))
    real_s_p = float(np.mean(predict_passages(clock_model, s_imgs, device=device, bs=48, meta=clock_meta)))
    print(f"[*] Val Cohort: {len(young_files)} young (P={real_y_p:.2f}), {len(senes_files)} senescent (P={real_s_p:.2f})", flush=True)

    json_path = out_dir / "ldm_val_sweep_metrics.json"
    records = []
    done_keys = set()
    if not args.force and json_path.exists() and not args.smoke:
        old = json.loads(json_path.read_text(encoding="utf-8"))
        # resume only records made with the current output format and decoder (old q75 records of the requested
        # families are re-evaluated; records of other families are kept unchanged, as before)
        records = [r for r in old.get("results", []) if r["model"] not in args.families
                   or (r.get("jpeg_quality") == BC.OUTPUT_JPEG_QUALITY and r.get("decoder") == BC.VAE_DECODER)]
        done_keys = {(r["model"], int(r["epoch"])) for r in records}
        print(f"[*] Resuming: {len(done_keys)} checkpoints already evaluated "
              f"({len(old.get('results', [])) - len(records)} older-format records dropped).", flush=True)

    ck_dir = BASE_DIR / "checkpoints" / "ldm"
    jobs = ([("ldm_v12", ep, ck_dir / ck) for ep, ck in V12_CHECKPOINTS]
            + [("ldm_v16", ep, ck_dir / ck) for ep, ck in V16_CHECKPOINTS]
            + [("ldm_v16_noprior", ep, ck_dir / ck) for ep, ck in V16_NOPRIOR_CHECKPOINTS])

    jobs = [j for j in jobs if j[0] in args.families]
    if args.smoke:
        family, ep, ckpt_path = next(j for j in jobs if j[2].exists())
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        bs = args.batch_size
        rec = evaluate_checkpoint(family, ep, ckpt_path, young_dir, senes_dir, young_files[:bs], senes_files[:bs],
                                  real_y_p, real_s_p, classifier, clock_model, clock_meta, out_dir / "_smoke",
                                  device, bs, args.seed)
        peak = torch.cuda.max_memory_reserved() / 1024 ** 3 if torch.cuda.is_available() else float("nan")
        shutil.rmtree(out_dir / "_smoke", ignore_errors=True)
        print(f"[SMOKE] sweep_ldm_val {family} ep{ep} bs={bs}: acc {rec['overall_acc']:.1f} "
              f"time {time.time() - t0:.0f}s peak reserved {peak:.2f} GB", flush=True)
        return
    for idx, (family, ep, ckpt_path) in enumerate(jobs, 1):
        if (family, ep) in done_keys:
            print(f"[{idx}/{len(jobs)}] Skipping cached {family} Ep {ep}", flush=True)
            continue
        if not ckpt_path.exists():
            print(f"[{idx}/{len(jobs)}] Missing checkpoint {ckpt_path}, skipping", flush=True)
            continue

        print(f"\n[{idx}/{len(jobs)}] Evaluating {family} Epoch {ep} ({ckpt_path.name})...", flush=True)
        rec = evaluate_checkpoint(
            family, ep, ckpt_path, young_dir, senes_dir, young_files, senes_files,
            real_y_p, real_s_p, classifier, clock_model, clock_meta, tmp_root,
            device, args.batch_size, args.seed
        )
        records.append(rec)
        done_keys.add((family, ep))
        save_results(out_dir, records, real_y_p, real_s_p)
        print(
            f"  -> Overall ACC={rec['overall_acc']:.2f}% (Ag {rec['aging_acc']:.2f}%, Rj {rec['reju_acc']:.2f}%) | "
            f"Mean FID={rec['mean_fid']:.2f} (Ag {rec['aging_fid']:.2f}, Rj {rec['reju_fid']:.2f}) | {rec['elapsed_s']}s",
            flush=True,
        )

    for fam in args.families:
        S1.reselect_ldm(str(json_path), fam)
    print("\n[FINISHED] LDM validation epoch sweep complete!")


if __name__ == "__main__":
    main()
