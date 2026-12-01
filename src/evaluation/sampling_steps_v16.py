# -*- coding: utf-8 -*-
"""
Batched DDIM Sampling Steps Ablation for Flagship LDM v16 Stage 2 MSC (processed_v5/test)
-----------------------------------------------------------------------------------------
Evaluates N in [1, 2, 5, 10, 25, 50] DDIM steps across all 672 held-out test cells
(338 Young -> Aging, 334 Senescent -> Rejuvenation) using batch_size=8 + bf16 autocast.
Measures:
  1. ResNet-18 v2.5 Target Accuracy (%) & Confidence (%)
  2. PassageClock v3.5 Predicted Passage (P) & Shift (dP)
  3. Image Shannon Entropy (bits) & Pixel Deformation Energy (|I_N - I_in|)
Outputs CSV, JSON summary, statistical report, and 300 DPI Times New Roman figure to
`results/morphological_validation/`.
"""

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

os.environ["PYTHONIOENCODING"] = "utf-8"

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from models.ldm.model_v16 import CELL_MSC, CellLDM_v16

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

STEP_COUNTS = [1, 2, 5, 10, 25, 50]


def set_seed(seed: int = 2026):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def compute_shannon_entropy(gray_u8: np.ndarray, num_bins: int = 64) -> float:
    counts, _ = np.histogram(gray_u8.ravel(), bins=num_bins, range=(0, 256))
    tot = counts.sum()
    if tot == 0:
        return 0.0
    probs = counts[counts > 0].astype(np.float64) / float(tot)
    return float(-np.sum(probs * np.log2(probs)))


def load_models(device: str):
    ldm_ckpt = BASE_DIR / "checkpoints" / "ldm" / "best_model_v16_stage2_msc.pt"
    ldm = CellLDM_v16().to(device)
    ck = torch.load(ldm_ckpt, map_location="cpu")
    ldm.load_state_dicts(ck)
    ldm.vae.enable_slicing()
    ldm.eval()
    del ck
    gc.collect()

    cls_ckpt = BASE_DIR / "checkpoints" / "classifier" / "classifier_v2_5_resnet.pth"
    classifier = Classifier(output_size=2).to(device)
    classifier.load_state_dict(torch.load(cls_ckpt, map_location=device, weights_only=True))
    classifier.eval()

    clock_model, clock_meta = load_passage_clock(get_default_v3_5_ckpt(str(BASE_DIR)), device=device)
    return ldm, classifier, clock_model, clock_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = BASE_DIR / "results" / "morphological_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "v16_sampling_steps_metrics.csv"

    ldm, classifier, clock_model, clock_meta = load_models(device)

    ldm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    cls_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    cls_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    existing = {}
    if not args.force and csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing[(row["Task"], row["Filename"], int(row["Steps"]))] = row
        print(f"[*] Resuming: found {len(existing)} existing records in {csv_path}", flush=True)

    tasks = [
        ("Aging", BASE_DIR / "data" / "processed_v5" / "test" / "young", 20.0, 0, 0.75, 4.0),
        ("Rejuvenation", BASE_DIR / "data" / "processed_v5" / "test" / "senescent", 3.5, 1, 0.65, 3.5),
    ]

    records = []
    t_all = time.time()

    for task_name, in_dir, target_p, cls_target, strength, cfg in tasks:
        files = sorted(f for f in os.listdir(in_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        print(f"\n[*] {task_name}: {len(files)} test cells across steps {STEP_COUNTS}", flush=True)

        # Baseline input passages
        in_imgs_01 = torch.stack([transforms.ToTensor()(Image.open(in_dir / fn).convert("RGB")) for fn in files])
        in_passages = predict_passages(clock_model, in_imgs_01, device=device, bs=48, meta=clock_meta)
        in_p_map = {fn: float(p) for fn, p in zip(files, in_passages)}

        for step_n in STEP_COUNTS:
            todo = [fn for fn in files if (task_name, fn, step_n) not in existing]
            if not todo:
                for fn in files:
                    r = existing[(task_name, fn, step_n)]
                    records.append(
                        {
                            "Task": r["Task"],
                            "Filename": r["Filename"],
                            "Steps": int(r["Steps"]),
                            "Transition_Success": int(r["Transition_Success"]),
                            "Target_Confidence_Pct": float(r["Target_Confidence_Pct"]),
                            "Input_Passage": float(r["Input_Passage"]),
                            "Pred_Passage": float(r["Pred_Passage"]),
                            "Delta_P": float(r["Delta_P"]),
                            "Shannon_Entropy_bits": float(r["Shannon_Entropy_bits"]),
                            "Deformation_Energy": float(r["Deformation_Energy"]),
                        }
                    )
                print(f"    Step N={step_n:2d}: loaded {len(files)} from cache.", flush=True)
                continue

            t0 = time.time()
            set_seed(args.seed)
            for start in range(0, len(files), args.batch_size):
                batch_fns = files[start : start + args.batch_size]
                if all((task_name, fn, step_n) in existing for fn in batch_fns):
                    for fn in batch_fns:
                        r = existing[(task_name, fn, step_n)]
                        records.append(
                            {
                                "Task": r["Task"],
                                "Filename": r["Filename"],
                                "Steps": int(r["Steps"]),
                                "Transition_Success": int(r["Transition_Success"]),
                                "Target_Confidence_Pct": float(r["Target_Confidence_Pct"]),
                                "Input_Passage": float(r["Input_Passage"]),
                                "Pred_Passage": float(r["Pred_Passage"]),
                                "Delta_P": float(r["Delta_P"]),
                                "Shannon_Entropy_bits": float(r["Shannon_Entropy_bits"]),
                                "Deformation_Energy": float(r["Deformation_Energy"]),
                            }
                        )
                    continue

                pils_in = [Image.open(in_dir / fn).convert("RGB") for fn in batch_fns]
                x_in = torch.stack([ldm_tf(im) for im in pils_in]).to(device)
                b = len(batch_fns)
                p_t = torch.full((b,), float(target_p), dtype=torch.float32, device=device)
                c_t = torch.full((b,), CELL_MSC, dtype=torch.long, device=device)

                with torch.inference_mode():
                    out_01 = ldm.translate(
                        x_in,
                        target_passage=p_t,
                        cell_type=c_t,
                        strength=strength,
                        num_steps=step_n,
                        use_ema=True,
                        guidance_scale=cfg,
                    )
                out_01_f32 = out_01.float().clamp(0.0, 1.0)
                with torch.inference_mode():
                    logits = classifier((out_01_f32 - cls_mean) / cls_std)
                    probs = F.softmax(logits, dim=1).cpu().numpy()
                preds_p = predict_passages(clock_model, out_01_f32.cpu(), device=device, bs=48, meta=clock_meta)

                out_u8 = (out_01_f32.cpu().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
                for idx, fn in enumerate(batch_fns):
                    np_in = np.asarray(pils_in[idx], dtype=np.float32)
                    np_out = out_u8[idx]
                    gray = cv2.cvtColor(np_out, cv2.COLOR_RGB2GRAY)
                    ent = compute_shannon_entropy(gray)
                    diff_e = float(np.mean(np.abs(np_out.astype(np.float32) - np_in)))
                    pred_cls = int(np.argmax(probs[idx]))
                    conf = float(probs[idx, cls_target] * 100.0)
                    p_in_val = in_p_map[fn]
                    p_out_val = float(preds_p[idx])
                    records.append(
                        {
                            "Task": task_name,
                            "Filename": fn,
                            "Steps": step_n,
                            "Transition_Success": int(pred_cls == cls_target),
                            "Target_Confidence_Pct": round(conf, 2),
                            "Input_Passage": round(p_in_val, 3),
                            "Pred_Passage": round(p_out_val, 3),
                            "Delta_P": round(p_out_val - p_in_val, 3),
                            "Shannon_Entropy_bits": round(ent, 4),
                            "Deformation_Energy": round(diff_e, 3),
                        }
                    )
            dt = time.time() - t0
            sub = [r for r in records if r["Task"] == task_name and r["Steps"] == step_n]
            acc = np.mean([r["Transition_Success"] for r in sub]) * 100.0
            dp = np.mean([r["Delta_P"] for r in sub])
            print(f"    Step N={step_n:2d} done in {dt:.1f}s -> ACC={acc:.2f}%, dP={dp:+.2f}P", flush=True)

    # Save CSV
    fieldnames = [
        "Task",
        "Filename",
        "Steps",
        "Transition_Success",
        "Target_Confidence_Pct",
        "Input_Passage",
        "Pred_Passage",
        "Delta_P",
        "Shannon_Entropy_bits",
        "Deformation_Energy",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

    # Summary JSON & Report
    summary = {"steps": STEP_COUNTS, "elapsed_s": round(time.time() - t_all, 1), "tasks": {}}
    rep_lines = [
        "=" * 86,
        "LDM v16 STAGE 2 DDIM SAMPLING STEPS ABLATION (processed_v5/test, N=672, bf16 bs=8)",
        "=" * 86,
    ]
    for task_name in ["Aging", "Rejuvenation"]:
        summary["tasks"][task_name] = []
        rep_lines.append(f"\n--- {task_name.upper()} ---")
        for s in STEP_COUNTS:
            sub = [r for r in records if r["Task"] == task_name and r["Steps"] == s]
            row = {
                "steps": s,
                "n": len(sub),
                "acc_pct": float(np.mean([r["Transition_Success"] for r in sub]) * 100.0),
                "conf_pct": float(np.mean([r["Target_Confidence_Pct"] for r in sub])),
                "delta_p": float(np.mean([r["Delta_P"] for r in sub])),
                "entropy_bits": float(np.mean([r["Shannon_Entropy_bits"] for r in sub])),
                "deformation_energy": float(np.mean([r["Deformation_Energy"] for r in sub])),
            }
            summary["tasks"][task_name].append(row)
            rep_lines.append(
                f"  N={s:2d} | ACC={row['acc_pct']:5.2f}% | Conf={row['conf_pct']:5.2f}% | "
                f"dP={row['delta_p']:+6.2f}P | Def={row['deformation_energy']:5.2f} | H={row['entropy_bits']:.3f}"
            )
    (out_dir / "v16_sampling_steps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "v16_sampling_steps_report.txt").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # 300 DPI Times New Roman 1x3 Convergence Figure
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    for task_name, color in [("Aging", "#b91c1c"), ("Rejuvenation", "#2563eb")]:
        rows = summary["tasks"][task_name]
        xs = [r["steps"] for r in rows]
        axes[0].plot(xs, [r["acc_pct"] for r in rows], marker="o", lw=2.2, color=color, label=f"{task_name} ACC (%)")
        axes[0].plot(xs, [r["conf_pct"] for r in rows], marker="s", lw=1.6, ls="--", color=color, alpha=0.7, label=f"{task_name} Conf (%)")
        axes[1].plot(xs, [r["delta_p"] for r in rows], marker="o", lw=2.2, color=color, label=f"{task_name} ΔP")
        axes[2].plot(xs, [r["deformation_energy"] for r in rows], marker="o", lw=2.2, color=color, label=f"{task_name} |I_N - I_in|")

    axes[0].set_title("A. Phenotype Conversion vs. DDIM Steps", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("DDIM Sampling Steps (N)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("ResNet-18 Rate (%)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(STEP_COUNTS)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="#111827", lw=1.0)
    axes[1].set_title("B. PassageClock v3.5 Shift vs. DDIM Steps", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("DDIM Sampling Steps (N)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Paired Shift ΔP (Passages)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(STEP_COUNTS)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    axes[2].set_title("C. Pixel Deformation Energy vs. DDIM Steps", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("DDIM Sampling Steps (N)", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Mean |I_N − I_in| (0–255)", fontsize=10, fontweight="bold")
    axes[2].set_xticks(STEP_COUNTS)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("LDM v16 Stage 2 Multi-Step Transport Ablation on Frozen Test Set (N = 672)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_v16_sampling_steps_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[FINISHED] Sampling steps ablation saved in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
