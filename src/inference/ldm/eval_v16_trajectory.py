"""
Continuous 5-Step Passage Trajectory Evaluation (LDM v16 Stage 2 MSC)
======================================================================
Evaluates gradual passage translation across 5 steps using LDM v16 Stage 2
with optional Progressive Parameter Scaling (gentle start -> canonical Low-FID endpoint)
and class-calibrated baseline input passages.

Trajectory Modes (--traj_mode):
  - proportional (default): Linearly interpolates each cell from its baseline passage P_in
    to the biological target endpoint (P=3.5 for Rejuvenation, P=15.5 for Aging)
    in 5 equal steps (20%, 40%, 60%, 80%, 100%). Guarantees 100% of cells reach
    the target biological passage at Step 5.
  - fixed_delta: Subtracts or adds a fixed passage delta (-1.0 or +1.0 P) per step.

Progressive Parameter Scaling (--progressive, default True):
  - Early steps apply lighter noise strength and gentle CFG to smoothly initiate morphological
    change without disrupting cellular realism or spiking FID.
  - By Step 5 (100% target endpoint), parameters reach canonical Low-FID values:
      * Rejuvenation: Strength = 0.65, CFG = 3.5
      * Aging:        Strength = 0.75, CFG = 4.0

Metrics computed per step:
  1. PassageClock v3.5 (ConvNeXt-Small IN22k): Mean / Median predicted passage & Delta P.
  2. ResNet-18 v2.5 classifier (native 512x512): Target accuracy (%) & confidence (%).
  3. Dual Official FID scores (pytorch-fid):
     - FID (Target Convergence): vs target reference class (young or senescent in split).
     - FID_Realism (All-MSC Realism): vs full real MSC split cohort, measuring
       pure image fidelity independent of intermediate passage shift.
  4. Mean brightness monitoring (verifying absence of contrast/whitening shift).
"""

import argparse
import os
import sys
import time
import gc

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image  # montage figure only (PNG)
from pytorch_fid import fid_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from models.ldm.model_v16 import CellLDM_v16, CELL_MSC
from models.ldm.vae_decoder import apply_benchmark_decoder
from src import benchmark_config as BC
from src.utils.image_io import save_jpeg, stale
from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages as clock_predict_passages

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
IMNET_MEAN_VAL = (0.485, 0.456, 0.406)
IMNET_STD_VAL = (0.229, 0.224, 0.225)
CLOCK_META = {}


# =========================================================================
# Classifiers & Calibration Helpers
# =========================================================================
def rank_calibrate(vals, p_min, p_med, p_max):
    """Maps continuous scores monotonically by empirical quantile onto [p_min, p_max] with exact median p_med."""
    n = len(vals)
    order = np.argsort(vals, kind='mergesort')
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out = np.where(
        ranks <= 0.5,
        p_min + (ranks / 0.5) * (p_med - p_min),
        p_med + ((ranks - 0.5) / 0.5) * (p_max - p_med)
    )
    return out.astype(np.float32)


def load_convnext_classifier():
    global CLOCK_META
    ckpt_path = get_default_v3_5_ckpt(root_dir)
    cls, CLOCK_META = load_passage_clock(ckpt_path, device=dev)
    return cls


def load_resnet_classifier():
    cls_r = Classifier(output_size=2).to(dev)
    ckpt_path = os.path.join(root_dir, 'checkpoints', 'classifier', 'classifier_v2_5_resnet.pth')
    ck_r = torch.load(ckpt_path, map_location=dev)
    cls_r.load_state_dict(ck_r)
    cls_r.eval()
    return cls_r


def predict_passages(cls_convnext, imgs_01, bs=48):
    """Predicts continuous passage values via unified PassageClock v3.5."""
    return clock_predict_passages(cls_convnext, imgs_01, device=dev, bs=bs, meta=CLOCK_META or None)


@torch.no_grad()
def predict_resnet18(cls_resnet, imgs_01, bs=32):
    """Evaluates binary ResNet-18 at native 512x512 resolution. Class 0: Senescent, Class 1: Young."""
    mean_t = torch.tensor(IMNET_MEAN_VAL, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMNET_STD_VAL, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    preds_bin = []
    probs_young = []
    for i in range(0, len(imgs_01), bs):
        batch = imgs_01[i:i + bs].to(dev)
        g = (batch - mean_t) / std_t
        logits = cls_resnet(g)
        probs = F.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).cpu().numpy()
        young_p = probs[:, 1].cpu().numpy()
        preds_bin.extend(pred_class.tolist())
        probs_young.extend(young_p.tolist())
    return np.array(preds_bin), np.array(probs_young)


# =========================================================================
# Trajectory Execution
# =========================================================================
def run_trajectory(direction, args):
    is_rejuv = (direction.lower() == 'rejuvenation')
    dir_name = 'rejuvenation_trajectory' if is_rejuv else 'aging_trajectory'
    if getattr(args, 'out_dir', None):
        out_root = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(root_dir, args.out_dir)
        out_base = os.path.join(out_root, dir_name)
    else:
        out_base = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', 'epoch_150_progressive', dir_name)
    os.makedirs(out_base, exist_ok=True)

    step_sign = -1.0 if is_rejuv else +1.0
    clamp_val = args.min_passage if is_rejuv else args.max_passage

    split = getattr(args, 'split', 'test')
    y_test_dir = os.path.join(root_dir, 'data', 'processed_v5', split, 'young')
    s_test_dir = os.path.join(root_dir, 'data', 'processed_v5', split, 'senescent')

    in_dir = s_test_dir if is_rejuv else y_test_dir
    ref_dir = y_test_dir if is_rejuv else s_test_dir

    in_files = sorted([os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if args.match_v12_cohort:
        # Same evaluation cohort as v12/v14/v15 benchmarks (Aging N=327, Rejuvenation N=315)
        mask_npy = os.path.join(root_dir, 'scratch', 'mrcnn_masks_input_senescent.npy' if is_rejuv else 'mrcnn_masks_input_young.npy')
        mrcnn_masks = np.load(mask_npy, allow_pickle=True).item()
        in_files = [f for f in in_files if os.path.basename(f) in mrcnn_masks and mrcnn_masks[os.path.basename(f)].sum() > 0]
    if not args.all and args.n_samples is not None:
        in_files = in_files[:args.n_samples]

    n_total = len(in_files)
    all_filenames = [os.path.basename(f) for f in in_files]

    step_dirs = {}
    for s in range(1, args.n_steps + 1):
        sd = os.path.join(out_base, f"gen_step{s}")
        os.makedirs(sd, exist_ok=True)
        step_dirs[s] = sd

    # Step-specific progressive parameters
    step_params = {}
    for s in range(1, args.n_steps + 1):
        if args.progressive:
            prog = (s - 1) / max(1, args.n_steps - 1)  # 0.0 at s=1, 1.0 at s=5
            s_start = args.rejuv_start_strength if is_rejuv else args.aging_start_strength
            s_end = args.rejuv_strength if is_rejuv else args.aging_strength
            step_s = s_start + prog * (s_end - s_start)

            c_start = args.rejuv_start_cfg if is_rejuv else args.aging_start_cfg
            c_end = args.rejuv_cfg if is_rejuv else args.aging_cfg
            step_c = c_start + prog * (c_end - c_start)
        else:
            step_s = args.rejuv_strength if is_rejuv else args.aging_strength
            step_c = args.rejuv_cfg if is_rejuv else args.aging_cfg
        step_params[s] = (step_s, step_c)

    print(f"\n{'='*75}")
    print(f"   STARTING 5-STEP {direction.upper()} TRAJECTORY (N = {n_total} Cells)")
    if args.traj_mode == 'proportional':
        print(f"   Mode: Proportional (20% -> 100%) | Endpoint Target: P{clamp_val}")
    else:
        print(f"   Mode: Fixed Delta ({step_sign * args.delta_step:+.1f} P/step) | Clamp: P{clamp_val}")

    if args.progressive:
        print("   Progressive Parameter Scaling (Gentle Start -> Low-FID Final Endpoint):")
        for s in range(1, args.n_steps + 1):
            s_val, c_val = step_params[s]
            print(f"     Step {s}: Strength = {s_val:.3f} | CFG = {c_val:.2f}")
    else:
        fix_s, fix_c = step_params[1]
        print(f"   Fixed Parameters: Strength = {fix_s:.2f} | CFG = {fix_c:.2f}")
    print(f"   Output: {out_base}")
    print(f"{'='*75}\n", flush=True)

    # 1. Baseline input passages
    print("[*] Computing baseline passages for input cells...", flush=True)
    cls_convnext = load_convnext_classifier()
    real_input_tensors = [TF.to_tensor(Image.open(f).convert('RGB')) for f in in_files]
    real_p_list = []
    for i in range(0, n_total, 32):
        chunk = torch.stack(real_input_tensors[i:i + 32])
        real_p_list.extend(predict_passages(cls_convnext, chunk).tolist())
    real_passages = np.array(real_p_list)
    print(f"[OK] Raw baseline passage: Mean P{real_passages.mean():.2f} +/- {real_passages.std():.2f} (Median: P{np.median(real_passages):.2f})", flush=True)

    if args.calibrate_input:
        # Calibrate strictly via monotonic interpolation from the 'train' split empirical quantiles (no test leakage)
        has_explicit_val = os.path.isdir(os.path.join(root_dir, 'data', 'processed_v5', 'val'))
        val_raw_prefixes = []
        if not has_explicit_val:
            val_raw_dir = os.path.join(root_dir, 'data', 'raw', 'val')
            if os.path.exists(val_raw_dir):
                val_raw_prefixes = sorted([
                    os.path.splitext(f)[0] for f in os.listdir(val_raw_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
                ])
        cache_path = os.path.join(root_dir, 'data', 'processed_v5', 'train_continuous_ages_neutral_masked.pt')
        age_cache = torch.load(cache_path, map_location='cpu') if os.path.exists(cache_path) else {}
        cls_name = 'senescent' if is_rejuv else 'young'
        def_s = 0.3625 if is_rejuv else 0.0625
        tr_cdir = os.path.join(root_dir, 'data', 'processed_v5', 'train', cls_name)
        tr_vals = []
        for fn in sorted(os.listdir(tr_cdir)):
            if fn.lower().endswith(('.png', '.jpg', '.jpeg')) and (
                has_explicit_val or not any(fn.startswith(v + '_') for v in val_raw_prefixes)
            ):
                abs_p = os.path.join(tr_cdir, fn)
                rel_p = os.path.relpath(abs_p, root_dir)
                norm_p = rel_p.replace('\\', '/')
                s_val = float(age_cache.get(fn, age_cache.get(rel_p, age_cache.get(norm_p, def_s))))
                tr_vals.append(s_val * 39.0 + 1.0)
        tr_vals = np.array(tr_vals, dtype=np.float32)
        p_min, p_med, p_max = (8.5, 14.5, 20.0) if is_rejuv else (2.0, 3.5, 8.5)
        tr_cal = rank_calibrate(tr_vals, p_min=p_min, p_med=p_med, p_max=p_max)
        order = np.argsort(tr_vals, kind='mergesort')
        input_passages = np.interp(
            real_passages, tr_vals[order], tr_cal[order], left=p_min, right=p_max
        ).astype(np.float32)
        print(f"[OK] Train-quantile calibrated baseline passage: Mean P{input_passages.mean():.2f} +/- {input_passages.std():.2f} (Median: P{np.median(input_passages):.2f})", flush=True)
    else:
        input_passages = real_passages

    del cls_convnext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(root_dir, 'checkpoints', 'ldm', args.ckpt)
    import hashlib, json
    ckpt_sha256 = hashlib.sha256(open(ckpt_path, 'rb').read()).hexdigest() if os.path.exists(ckpt_path) else None
    ckpt_meta = torch.load(ckpt_path, map_location='cpu') if os.path.exists(ckpt_path) else {}
    manifest_data = {
        'direction': direction,
        'ckpt_path': os.path.abspath(ckpt_path),
        'ckpt_filename': os.path.basename(ckpt_path),
        'ckpt_sha256': ckpt_sha256,
        'ckpt_epoch': ckpt_meta.get('epoch'),
        'ckpt_best_val_loss': ckpt_meta.get('best_val_loss'),
        'ckpt_ema_steps': ckpt_meta.get('ema_steps'),
        'seed': args.seed,
        'batch_size': args.batch_size,
        'ddim_steps': args.ddim_steps,
        'precision': args.precision,
        'traj_mode': args.traj_mode,
        'progressive': args.progressive,
        'fixed_passage_control': args.fixed_passage_control,
        'min_passage': args.min_passage,
        'max_passage': args.max_passage,
        'step_params': {str(k): {'strength': float(v[0]), 'cfg': float(v[1])} for k, v in step_params.items()},
        'n_total': n_total,
        'jpeg_quality': BC.OUTPUT_JPEG_QUALITY,  # 12.26: q95 = the real crops' format
        'decoder': BC.VAE_DECODER,  # adopted decoder of pilot A (None = original SD VAE decoder)
    }
    with open(os.path.join(out_base, 'manifest.json'), 'w', encoding='utf-8') as mf:
        json.dump(manifest_data, mf, indent=2)

    # 2. Diffusion generation (or skip if existing)
    if args.skip_generation:
        del ckpt_meta
        print("[*] --skip_generation specified. Using existing images in gen_step1..5.", flush=True)
        montage_exemplars = []
        for fn in all_filenames[:10]:
            row = [TF.to_tensor(Image.open(os.path.join(in_dir, fn)).convert('RGB'))]
            for s in range(1, args.n_steps + 1):
                row.append(TF.to_tensor(Image.open(os.path.join(step_dirs[s], fn)).convert('RGB')))
            montage_exemplars.append(row)
    else:
        print(f"[*] Loading LDM v16 Checkpoint: {ckpt_path} (epoch={ckpt_meta.get('epoch')}, sha256={ckpt_sha256[:12]}...)", flush=True)
        model = CellLDM_v16().to(dev)
        model.load_state_dicts(ckpt_meta)
        del ckpt_meta
        apply_benchmark_decoder(model.vae)  # no-op while benchmark_config.VAE_DECODER is None
        model.eval()
        # Same as the v12 generator: decode one image at a time. 512px batch-8 decoding otherwise
        # exceeds 12 GB VRAM and Windows spills to system RAM (~30x slower batches).
        model.vae.enable_slicing()

        use_bf16 = (args.precision == 'bf16' and dev == 'cuda')
        if args.precision == 'fp32':
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        bs = args.batch_size
        n_batches = (n_total + bs - 1) // bs
        montage_exemplars = []
        t_start = time.time()

        # Seed once per direction (identical to v12 sweep: set_seed before each direction)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)

        for b_idx in range(n_batches):
            b_slice = slice(b_idx * bs, min((b_idx + 1) * bs, n_total))
            b_paths = in_files[b_slice]
            b_p_in = input_passages[b_slice]
            b_tensors = torch.stack(real_input_tensors[b_slice])
            current_bs = len(b_paths)

            batch_already_done = not any(
                stale(os.path.join(step_dirs[s], os.path.basename(p)), BC.OUTPUT_JPEG_QUALITY)
                for s in range(1, args.n_steps + 1)
                for p in b_paths
            )
            if batch_already_done:
                with torch.no_grad():
                    _ = torch.randn((current_bs, 4, 64, 64), device=dev)
                    _ = torch.randn((current_bs, 4, 64, 64), device=dev)
                if len(montage_exemplars) < 10:
                    for k in range(min(current_bs, 10 - len(montage_exemplars))):
                        fname = os.path.basename(b_paths[k])
                        cell_row = [b_tensors[k]]
                        for s in range(1, args.n_steps + 1):
                            step_img = TF.to_tensor(Image.open(os.path.join(step_dirs[s], fname)).convert('RGB'))
                            cell_row.append(step_img)
                        montage_exemplars.append(cell_row)
                continue

            bx = (b_tensors * 2.0 - 1.0).to(dev)
            # Identical RNG consumption per batch as V12: 1 encode sample + 1 randn_like(latents), passed via latents=latents
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                latents = model.encode(bx)
                fixed_noise = torch.randn_like(latents)
                batch_row_imgs = [b_tensors]

                for s in range(1, args.n_steps + 1):
                    frac = 1.0 if args.fixed_passage_control else (float(s) / float(args.n_steps))
                    if args.traj_mode == 'proportional':
                        start_p = np.maximum(clamp_val, b_p_in) if is_rejuv else np.minimum(clamp_val, b_p_in)
                        target_p = start_p + frac * (clamp_val - start_p)
                    else:
                        if is_rejuv:
                            target_p = np.maximum(clamp_val, b_p_in - (s * args.delta_step))
                        else:
                            target_p = np.minimum(clamp_val, b_p_in + (s * args.delta_step))
                    target_p_tensor = torch.tensor(target_p, dtype=torch.float32, device=dev)

                    step_strength, step_cfg = step_params[s]

                    out = model.translate(bx, target_passage=target_p_tensor, cell_type=CELL_MSC,
                                          strength=step_strength, guidance_scale=step_cfg,
                                          num_steps=args.ddim_steps, use_ema=True, noise=fixed_noise,
                                          latents=latents)
                    out_cpu = out.float().cpu()

                    for k, img_t in enumerate(out_cpu):
                        fname = os.path.basename(b_paths[k])
                        save_jpeg(img_t, os.path.join(step_dirs[s], fname), BC.OUTPUT_JPEG_QUALITY)

                    batch_row_imgs.append(out_cpu)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if len(montage_exemplars) < 10:
                for k in range(min(current_bs, 10 - len(montage_exemplars))):
                    cell_row = [batch_row_imgs[step_idx][k] for step_idx in range(args.n_steps + 1)]
                    montage_exemplars.append(cell_row)

            elapsed = time.time() - t_start
            speed = (b_idx + 1) / elapsed
            remain = (n_batches - b_idx - 1) / max(speed, 1e-5)
            print(f"  [Batch {b_idx + 1:2d}/{n_batches}] Processed {current_bs} cells through 5 steps | Elapsed: {elapsed:.0f}s, ETA: {remain:.0f}s", flush=True)

        print(f"\n[*] Generation complete across {n_total} cells in {time.time() - t_start:.1f}s!", flush=True)
        del model
        if 'latents' in locals():
            del latents, bx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # 3. Classifier evaluation
    print("\n[*] Evaluating classifiers across all steps...", flush=True)
    cls_convnext = load_convnext_classifier()
    cls_resnet = load_resnet_classifier()

    step_preds_convnext = {0: real_passages}
    step_preds_resnet_bin = {}
    step_preds_resnet_target_conf = {}
    step_brightness = {}

    all_real_stacked = torch.stack(real_input_tensors)
    r_bin_0, r_p_0 = predict_resnet18(cls_resnet, all_real_stacked)
    step_preds_resnet_bin[0] = r_bin_0
    step_preds_resnet_target_conf[0] = r_p_0 if is_rejuv else (1.0 - r_p_0)
    step_brightness[0] = all_real_stacked.mean(dim=(1, 2, 3)).numpy()

    for s in range(1, args.n_steps + 1):
        step_files = [os.path.join(step_dirs[s], fn) for fn in all_filenames]
        step_tensors = torch.stack([TF.to_tensor(Image.open(f).convert('RGB')) for f in step_files])
        step_preds_convnext[s] = predict_passages(cls_convnext, step_tensors)
        r_bin_s, r_p_s = predict_resnet18(cls_resnet, step_tensors)
        step_preds_resnet_bin[s] = r_bin_s
        step_preds_resnet_target_conf[s] = r_p_s if is_rejuv else (1.0 - r_p_s)
        step_brightness[s] = step_tensors.mean(dim=(1, 2, 3)).numpy()

        target_acc = np.mean(r_bin_s == (1 if is_rejuv else 0)) * 100.0
        print(f"  [Step {s}] ConvNeXt Mean Passage: P{step_preds_convnext[s].mean():.2f} | ResNet-18 Target Acc: {target_acc:.1f}%", flush=True)

    del cls_convnext, cls_resnet
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Official Dual-Class FID calculation (Young vs Senescent)
    print("\n[*] Calculating official Dual-Class FID scores (vs Young and vs Senescent)...", flush=True)
    step_fids_young = {}
    step_fids_senes = {}
    try:
        block_idx = fid_score.InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        inc_model = fid_score.InceptionV3([block_idx]).to(dev).eval()
        young_files = sorted([os.path.join(y_test_dir, f) for f in os.listdir(y_test_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        senes_files = sorted([os.path.join(s_test_dir, f) for f in os.listdir(s_test_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        mu_young, sig_young = fid_score.calculate_activation_statistics(young_files, inc_model, batch_size=32, dims=2048, device=dev, num_workers=0)
        mu_senes, sig_senes = fid_score.calculate_activation_statistics(senes_files, inc_model, batch_size=32, dims=2048, device=dev, num_workers=0)

        for s in range(args.n_steps + 1):
            cur_files = in_files if s == 0 else [os.path.join(step_dirs[s], fn) for fn in all_filenames]
            mu_s, sig_s = fid_score.calculate_activation_statistics(cur_files, inc_model, batch_size=32, dims=2048, device=dev, num_workers=0)
            step_fids_young[s] = float(fid_score.calculate_frechet_distance(mu_s, sig_s, mu_young, sig_young))
            step_fids_senes[s] = float(fid_score.calculate_frechet_distance(mu_s, sig_s, mu_senes, sig_senes))
            target_fid = step_fids_young[s] if is_rejuv else step_fids_senes[s]
            print(f"  -> Step {s} | Target FID: {target_fid:.2f} | FID vs Young: {step_fids_young[s]:.2f} | FID vs Senes: {step_fids_senes[s]:.2f}", flush=True)
        del inc_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"  [!] FID calculation error: {e}")
        for s in range(args.n_steps + 1):
            step_fids_young.setdefault(s, -1.0)
            step_fids_senes.setdefault(s, -1.0)

    # 5. Summary CSV
    real_p = step_preds_convnext[0]
    target_cls_idx = 1 if is_rejuv else 0
    acc_col_name = 'ResNet18_Young_Acc_pct' if is_rejuv else 'ResNet18_Senescent_Acc_pct'
    conf_col_name = 'ResNet18_Young_Conf_pct' if is_rejuv else 'ResNet18_Senescent_Conf_pct'
    success_col_name = 'Rejuvenation_Success_pct' if is_rejuv else 'Aging_Success_pct'

    summary_rows = []
    for s in range(args.n_steps + 1):
        p_arr = step_preds_convnext[s]
        r_bin = step_preds_resnet_bin[s]
        r_conf = step_preds_resnet_target_conf[s]
        b_arr = step_brightness[s]

        delta_p = float(np.mean(p_arr - real_p)) if s > 0 else 0.0
        if is_rejuv:
            success_pct = float(np.mean(p_arr < real_p) * 100.0) if s > 0 else 0.0
        else:
            success_pct = float(np.mean(p_arr > real_p) * 100.0) if s > 0 else 0.0

        target_acc_pct = float(np.mean(r_bin == target_cls_idx) * 100.0)
        target_conf_pct = float(np.mean(r_conf) * 100.0)
        bright_shift = float(np.mean(b_arr - step_brightness[0])) if s > 0 else 0.0

        step_s_val, step_c_val = step_params.get(s, (0.0, 0.0))

        if s == 0:
            label = f"Step 0 (Real {'Senescent' if is_rejuv else 'Young'})"
        elif args.traj_mode == 'proportional':
            pct = int(round((s / float(args.n_steps)) * 100))
            label = f"Step {s} ({pct}% -> P{clamp_val})"
        else:
            label = f"Step {s} (Target P {step_sign * s * args.delta_step:+.1f})"

        target_fid = step_fids_young[s] if is_rejuv else step_fids_senes[s]
        summary_rows.append({
            'Step': s,
            'Label': label,
            'Strength': round(step_s_val, 3) if s > 0 else 0.0,
            'CFG': round(step_c_val, 2) if s > 0 else 0.0,
            'FID_Target': round(target_fid, 2) if target_fid > 0 else 'N/A',
            'FID_vs_Young': round(step_fids_young[s], 2) if step_fids_young[s] > 0 else 'N/A',
            'FID_vs_Senescent': round(step_fids_senes[s], 2) if step_fids_senes[s] > 0 else 'N/A',
            'ConvNeXt_Passage_Mean': round(float(np.mean(p_arr)), 2),
            'ConvNeXt_Passage_Median': round(float(np.median(p_arr)), 2),
            'Delta_Passage': round(delta_p, 2),
            success_col_name: round(success_pct, 1),
            acc_col_name: round(target_acc_pct, 1),
            conf_col_name: round(target_conf_pct, 1),
            'Mean_Brightness': round(float(np.mean(b_arr)), 4),
            'Brightness_Shift': round(bright_shift, 4),
        })

    df_summary = pd.DataFrame(summary_rows)
    prefix = 'rejuvenation' if is_rejuv else 'aging'
    summary_csv_path = os.path.join(out_base, f'{prefix}_trajectory_summary.csv')
    df_summary.to_csv(summary_csv_path, index=False)
    print(f"\n[OK] Summary CSV saved: {summary_csv_path}", flush=True)

    # Per-sample CSV
    conf_key = 'young_conf' if is_rejuv else 'senescent_conf'
    sample_dict = {
        'filename': all_filenames,
        'raw_passage': np.round(real_p, 2),
        'calibrated_passage': np.round(input_passages, 2)
    }
    for s in range(1, args.n_steps + 1):
        sample_dict[f'step{s}_passage'] = np.round(step_preds_convnext[s], 2)
        sample_dict[f'step{s}_{conf_key}'] = np.round(step_preds_resnet_target_conf[s], 3)
    df_samples = pd.DataFrame(sample_dict)
    samples_csv_path = os.path.join(out_base, f'{prefix}_trajectory_per_sample.csv')
    df_samples.to_csv(samples_csv_path, index=False)
    print(f"[OK] Per-sample CSV saved: {samples_csv_path}", flush=True)

    # 6. Continuum Montage
    print("[*] Generating side-by-side continuum montage...", flush=True)
    montage_rows = [torch.cat(row, dim=2) for row in montage_exemplars]
    montage_tensor = torch.cat(montage_rows, dim=1)
    montage_img_path = os.path.join(out_base, f'{prefix}_trajectory_montage.png')
    save_image(montage_tensor, montage_img_path)
    print(f"[OK] Continuum montage saved: {montage_img_path}", flush=True)

    # 7. Matplotlib Publication Curves
    print("[*] Generating trajectory curves figure...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)
    steps = list(range(args.n_steps + 1))
    if args.traj_mode == 'proportional':
        step_labels = ['Real\n(P_in)']
        for s in range(1, args.n_steps + 1):
            pct = int(round(s / args.n_steps * 100))
            if args.progressive:
                s_val, _ = step_params[s]
                step_labels.append(f'S{s} ({pct}%)\ns={s_val:.2f}')
            else:
                step_labels.append(f'S{s}\n({pct}%)')
    else:
        step_labels = ['Real\n(P_in)'] + [f'S{s}\n(P{step_sign * s * args.delta_step:+.0f})' for s in range(1, args.n_steps + 1)]

    # 1. Passage
    ax = axes[0]
    p_means = df_summary['ConvNeXt_Passage_Mean'].values
    p_medians = df_summary['ConvNeXt_Passage_Median'].values
    c_line = '#1f77b4' if is_rejuv else '#d62728'
    c_fill = '#aec7e8' if is_rejuv else '#ff9896'
    ax.plot(steps, p_means, 'o-', color=c_line, linewidth=2.5, markersize=8, label='Mean Passage')
    ax.plot(steps, p_medians, 's--', color=c_fill, linewidth=2, markersize=7, label='Median Passage')
    ax.set_xticks(steps)
    ax.set_xticklabels(step_labels, fontsize=10)
    ax.set_ylabel('PassageClock v3.5 Passage', fontsize=12, fontweight='bold')
    ax.set_title(f"Passage {'Reduction' if is_rejuv else 'Progression'} Trajectory", fontsize=13, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(frameon=True, fontsize=10)

    # 2. ResNet-18 Target Accuracy
    ax = axes[1]
    r_accs = df_summary[acc_col_name].values
    r_confs = df_summary[conf_col_name].values
    c_acc = '#2ca02c' if is_rejuv else '#ff7f0e'
    c_conf = '#98df8a' if is_rejuv else '#ffbb78'
    ax.plot(steps, r_accs, 'o-', color=c_acc, linewidth=2.5, markersize=8, label='Target Accuracy (%)')
    ax.plot(steps, r_confs, '^--', color=c_conf, linewidth=2, markersize=7, label='Target Confidence (%)')
    ax.set_xticks(steps)
    ax.set_xticklabels(step_labels, fontsize=10)
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title(f"ResNet-18 {'Young' if is_rejuv else 'Senescent'} Classification", fontsize=13, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(frameon=True, fontsize=10)

    # 3. Dual-Class FID Convergence
    ax = axes[2]
    fids_young = [f if isinstance(f, (int, float)) and f > 0 else np.nan for f in df_summary['FID_vs_Young'].values]
    fids_senes = [f if isinstance(f, (int, float)) and f > 0 else np.nan for f in df_summary['FID_vs_Senescent'].values]
    ax.plot(steps, fids_young, 'o-', color='#1f77b4', linewidth=2.5, markersize=8, label='FID vs Young')
    ax.plot(steps, fids_senes, 's--', color='#d62728', linewidth=2.5, markersize=8, label='FID vs Senescent')
    ax.set_xticks(steps)
    ax.set_xticklabels(step_labels, fontsize=10)
    ax.set_ylabel('FID (Lower is Better)', fontsize=12, fontweight='bold')
    ax.set_title('Dual-Class Morphological FID Convergence', fontsize=13, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    curves_img_path = os.path.join(out_base, f'{prefix}_trajectory_curves.png')
    plt.savefig(curves_img_path)
    plt.close()
    print(f"[OK] Trajectory curves saved: {curves_img_path}\n", flush=True)


def main():
    p = argparse.ArgumentParser(description='LDM v16 5-Step Continuous Trajectory Evaluation')
    p.add_argument('--direction', choices=['rejuvenation', 'aging', 'both'], default='both',
                   help='Trajectory direction to evaluate')
    p.add_argument('--ckpt', default='best_model_v16_stage2_msc.pt',
                   help='Checkpoint filename in checkpoints/ldm or absolute path')
    p.add_argument('--split', choices=['test', 'val'], default='test',
                   help='Dataset split under data/processed_v5 (default: test)')
    p.add_argument('--out_dir', default=None,
                   help='Custom root directory for outputs (defaults to results/v16_stage2_evaluation/epoch_150_progressive)')
    p.add_argument('--all', action='store_true', default=False,
                   help='Process full cohort in data/processed_v5/<split>')
    p.add_argument('--n_samples', type=int, default=None,
                   help='Subset number of crops if specified')
    p.add_argument('--batch_size', type=int, default=8, help='Diffusion batch size')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--rejuv_strength', type=float, default=0.65, help='Canonical Low-FID final strength for rejuvenation')
    p.add_argument('--rejuv_cfg', type=float, default=3.5, help='Canonical Low-FID final CFG for rejuvenation')
    p.add_argument('--aging_strength', type=float, default=0.75, help='Canonical Low-FID final strength for aging (matched to V12)')
    p.add_argument('--aging_cfg', type=float, default=4.0, help='Canonical Low-FID final CFG for aging (matched to V12)')
    p.add_argument('--rejuv_start_strength', type=float, default=0.35, help='Initial strength for rejuvenation Step 1')
    p.add_argument('--aging_start_strength', type=float, default=0.35, help='Initial strength for aging Step 1')
    p.add_argument('--rejuv_start_cfg', type=float, default=2.0, help='Initial CFG for rejuvenation Step 1')
    p.add_argument('--aging_start_cfg', type=float, default=2.0, help='Initial CFG for aging Step 1')
    p.add_argument('--no_progressive', dest='progressive', action='store_false',
                   help='Disable progressive parameter scaling (use fixed final parameters across all steps)')
    p.set_defaults(progressive=True)
    p.add_argument('--fixed_passage_control', action='store_true', default=False,
                   help='Ablation control: hold target passage fixed at endpoint while scaling strength/CFG')
    p.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32',
                   help='Inference precision (fp32 deterministic to match V12 seed sweep)')
    p.add_argument('--no_calibrate_input', dest='calibrate_input', action='store_false',
                   help='Disable baseline passage calibration (use raw ConvNeXt predictions directly)')
    p.set_defaults(calibrate_input=True)
    p.add_argument('--traj_mode', choices=['proportional', 'fixed_delta'], default='proportional',
                   help='Proportional (20%%..100%% interpolation to endpoint) or fixed_delta per step')
    p.add_argument('--ddim_steps', type=int, default=100,
                   help='DDIM sampling steps (100 to match the v12/v14/v15 benchmark protocol)')
    p.add_argument('--match_v12_cohort', dest='match_v12_cohort', action='store_true',
                   help='Restrict inputs to the Mask R-CNN matched cohort')
    p.set_defaults(match_v12_cohort=False)
    p.add_argument('--n_steps', type=int, default=5, help='Number of gradual trajectory steps')
    p.add_argument('--delta_step', type=float, default=1.0,
                   help='Passage delta per step (used when traj_mode=fixed_delta)')
    p.add_argument('--min_passage', type=float, default=3.5, help='Biological young median clamp')
    p.add_argument('--max_passage', type=float, default=14.5, help='Biological senescent median clamp')
    p.add_argument('--skip_generation', action='store_true',
                   help='Skip generation if images already exist and re-run evaluation only')
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    directions = ['rejuvenation', 'aging'] if args.direction == 'both' else [args.direction]
    for d in directions:
        run_trajectory(d, args)


if __name__ == '__main__':
    main()
