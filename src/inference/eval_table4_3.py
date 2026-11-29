"""Calculate Input-Output Structural Preservation Metrics (Table 4.3: SSIM and LPIPS) on processed_v5."""

import argparse
import json
import os
import sys
import warnings

import lpips
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms
from tqdm import tqdm

warnings.filterwarnings("ignore")

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

IMG_EXTS = (".jpg", ".jpeg", ".png")


def resolve_v16_paths():
    traj_aging = os.path.join(
        root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5"
    )
    traj_rejuv = os.path.join(
        root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5"
    )
    if os.path.isdir(traj_aging) and os.path.isdir(traj_rejuv):
        return traj_aging, traj_rejuv
    return (
        os.path.join(root_dir, "results", "v16_stage2_evaluation", "lowfid_biotargets", "gen_aging"),
        os.path.join(root_dir, "results", "v16_stage2_evaluation", "lowfid_biotargets", "gen_rejuv"),
    )


def build_model_registry():
    v16_aging, v16_rejuv = resolve_v16_paths()
    return {
        "CycleGAN v2 (Seed 2026)": {
            "aging": os.path.join(root_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging"),
            "rejuv": os.path.join(root_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv"),
        },
        "LDM v16 Stage 2 (Ep 150, Seed 2026)": {
            "aging": v16_aging,
            "rejuv": v16_rejuv,
        },
        "CUT GAN (Seed 2026)": {
            "aging": os.path.join(root_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "aging"),
            "rejuv": os.path.join(root_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "rejuv"),
        },
        "LDM v12 Low-FID (Seed 2026)": {
            "aging": os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "aging"),
            "rejuv": os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv"),
        },
    }


def calculate_metrics(input_dir: str, generated_dir: str, loss_fn_alex, lpips_transform, device: str, desc: str = ""):
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(IMG_EXTS)])
    total_ssim = 0.0
    total_lpips = 0.0
    count = 0

    for img_name in tqdm(img_names, desc=desc, leave=False):
        in_path = os.path.join(input_dir, img_name)
        gen_path = os.path.join(generated_dir, img_name)
        if not os.path.exists(gen_path):
            continue

        img_in_pil = Image.open(in_path).convert("RGB")
        img_gen_pil = Image.open(gen_path).convert("RGB")
        if img_in_pil.size != img_gen_pil.size:
            img_gen_pil = img_gen_pil.resize(img_in_pil.size, Image.Resampling.LANCZOS)

        s = ssim(np.array(img_in_pil), np.array(img_gen_pil), channel_axis=-1, data_range=255)
        total_ssim += s

        img_in_t = lpips_transform(img_in_pil).unsqueeze(0).to(device)
        img_gen_t = lpips_transform(img_gen_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            l = loss_fn_alex(img_in_t, img_gen_t).item()
        total_lpips += l
        count += 1

    if count == 0:
        return 0.0, 0.0, 0
    return total_ssim / count, total_lpips / count, count


def parse_args():
    p = argparse.ArgumentParser(description="Compute Table 4.3 SSIM & LPIPS structural preservation metrics")
    p.add_argument("--split", choices=["test", "val"], default="test", help="Input ground-truth split under data/processed_v5")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_young = os.path.join(root_dir, "data", "processed_v5", args.split, "young")
    test_senes = os.path.join(root_dir, "data", "processed_v5", args.split, "senescent")

    print("=" * 80)
    print(" CALCULATING TABLE 4.3: INPUT-OUTPUT STRUCTURAL PRESERVATION METRICS ")
    print("=" * 80)
    print(f"Device: {device} | Ground-truth split: {args.split}")

    models_map = build_model_registry()
    available = {}
    for model_name, paths in models_map.items():
        if os.path.isdir(paths["aging"]) and os.path.isdir(paths["rejuv"]):
            available[model_name] = paths
        else:
            print(f"[SKIP] {model_name}: missing generated outputs ({paths['aging']} | {paths['rejuv']})")

    if not available:
        print("[SKIP] No generated model folders found for Table 4.3.")
        return

    print("[*] Loading LPIPS (AlexNet)...")
    loss_fn_alex = lpips.LPIPS(net="alex").to(device)
    loss_fn_alex.eval()
    lpips_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    results = []
    for model_name, paths in available.items():
        print(f"\nEvaluating: {model_name}")
        ssim_a, lpips_a, cnt_a = calculate_metrics(
            test_young, paths["aging"], loss_fn_alex, lpips_transform, device, f"Aging ({model_name})"
        )
        print(f"  Aging:        SSIM = {ssim_a:.4f} | LPIPS = {lpips_a:.4f} (N={cnt_a})")

        ssim_r, lpips_r, cnt_r = calculate_metrics(
            test_senes, paths["rejuv"], loss_fn_alex, lpips_transform, device, f"Rejuv ({model_name})"
        )
        print(f"  Rejuvenation: SSIM = {ssim_r:.4f} | LPIPS = {lpips_r:.4f} (N={cnt_r})")

        if cnt_a == 0 and cnt_r == 0:
            print(f"[SKIP] {model_name}: 0 matched files.")
            continue

        results.append({
            "model": model_name,
            "aging_ssim": round(float(ssim_a), 4),
            "aging_lpips": round(float(lpips_a), 4),
            "aging_n": int(cnt_a),
            "rejuv_ssim": round(float(ssim_r), 4),
            "rejuv_lpips": round(float(lpips_r), 4),
            "rejuv_n": int(cnt_r),
        })

    if not results:
        print("[SKIP] No valid matched model results to write.")
        return

    out_dir = os.path.join(root_dir, "results", "generated")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "table4_3_structural_metrics.csv")
    json_path = os.path.join(out_dir, "table4_3_structural_metrics.json")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 95)
    print("TABLE 4.3 FORMATTED RESULTS:")
    print("=" * 95)
    print(f"{'Direction':<20} | {'Model':<36} | {'SSIM ↑':<8} | {'LPIPS ↓':<8} | {'Interpretation'}")
    print("-" * 95)
    for r in results:
        interp_a = "Greater similarity to input" if r["aging_ssim"] > 0.85 else "Lower similarity (phenotypic restructuring)"
        print(f"{'Young -> Senescent':<20} | {r['model']:<36} | {r['aging_ssim']:<8.4f} | {r['aging_lpips']:<8.4f} | {interp_a}")
    print("-" * 95)
    for r in results:
        interp_r = "Greater similarity to input" if r["rejuv_ssim"] > 0.85 else "Lower similarity (phenotypic restructuring)"
        print(f"{'Senescent -> Young':<20} | {r['model']:<36} | {r['rejuv_ssim']:<8.4f} | {r['rejuv_lpips']:<8.4f} | {interp_r}")
    print("=" * 95)
    print(f"[OK] Saved Table 4.3 CSV  -> {csv_path}")
    print(f"[OK] Saved Table 4.3 JSON -> {json_path}")


if __name__ == "__main__":
    main()
