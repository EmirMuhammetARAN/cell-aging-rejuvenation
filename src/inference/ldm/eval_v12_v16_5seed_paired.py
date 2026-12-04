"""
Phase 2 & Phase 3 Unified Paired Evaluation Pipeline (LDM v12 vs LDM v16 Stage 2 MSC)
=====================================================================================
Executes the strictly matched, zero-leakage evaluation across all 5 seeds (42, 1024, 2026, 7777, 9999)
plus the Phase 3 Trajectory Control Ablation on Seed 2026.

Strict Protocol Enforcement:
  1. Identical Test Set: data/processed_v5/test, 100% blinded during training.
  2. Identical Sampling Protocol:
     - Batch Size = 8, sorted() filenames, 100 DDIM steps
     - Full FP32 deterministic inference (torch.backends.cudnn.deterministic = True)
     - Identical per-batch CUDA RNG consumption: 1 VAE encode sample + 1 torch.randn_like(latents) per batch
  3. Matched Canonical Endpoint Parameters:
     - Rejuvenation: Strength = 0.65, CFG = 3.5
     - Aging:        Strength = 0.75, CFG = 4.0
  4. Provenance Manifests:
     - Every output folder writes manifest.json with checkpoint SHA256, epoch, best_val_loss, seed, precision, and parameters.
  5. Complete Multi-Metric 5-Seed Reporting:
     - Both FID_vs_Young and FID_vs_Senescent AND ResNet-18 Accuracy & Confidence (Mean ± Std) for both V12 and V16.
"""

import os
import sys
import gc
import json
import time
import shutil
import hashlib
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF
from pytorch_fid import fid_score

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    except Exception:
        pass

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from models.ldm.model_lpips import CellLDM
from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from src.inference.ldm.eval_v16_trajectory import run_trajectory
from models.ldm.vae_decoder import apply_benchmark_decoder
from src import benchmark_config as BC
from src.utils.image_io import save_jpeg, stale

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def prevent_windows_sleep():
    """Prevents Windows from entering sleep or standby during long inference runs."""
    if sys.platform == 'win32':
        try:
            import ctypes
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            ES_AWAYMODE_REQUIRED = 0x00000040
            res = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
            if res != 0:
                print("[*] Windows sleep/standby prevention successfully activated.", flush=True)
            else:
                print("[!] Notice: SetThreadExecutionState returned 0.", flush=True)
        except Exception as ex:
            print(f"[!] Warning: Could not activate Windows sleep prevention: {ex}", flush=True)

SEEDS = [42, 1024, 2026, 7777, 9999]
BATCH_SIZE = 8
DDIM_STEPS = 100
AGING_STRENGTH = 0.75
AGING_CFG = 4.0
REJUV_STRENGTH = 0.65
REJUV_CFG = 3.5

TEST_YOUNG = os.path.join(root_dir, 'data', 'processed_v5', 'test', 'young')
TEST_SENES = os.path.join(root_dir, 'data', 'processed_v5', 'test', 'senescent')
from src.benchmark_config import V12_CKPT as V12_CKPT_PATH, V16_CKPT as V16_CKPT_PATH, V16_AGING_P, V16_REJUV_P  # val-selected
CLASSIFIER_CKPT = os.path.join(root_dir, 'checkpoints', 'classifier', 'classifier_v2_5_resnet.pth')


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_v12_model():
    print(f"[*] Loading LDM v12 Checkpoint: {V12_CKPT_PATH}", flush=True)
    model = CellLDM(num_classes=2).to(DEVICE)
    ckpt = torch.load(V12_CKPT_PATH, map_location='cpu')
    epoch = ckpt.get('epoch', 'last')
    state_key = 'ema_unet_state_dict' if 'ema_unet_state_dict' in ckpt else 'unet_state_dict'
    sd = ckpt[state_key]
    if 'class_embedding.weight' in sd:
        w = sd['class_embedding.weight']
        if w.shape[0] == 2:
            pad = torch.zeros(1, w.shape[1], device=w.device)
            sd['class_embedding.weight'] = torch.cat([w, pad], dim=0)
    model.unet.load_state_dict(sd)
    apply_benchmark_decoder(model.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    # Keep only the active EMA UNet weights on GPU (translate() falls back to model.unet)
    model.ema_unet = None
    model.vae.enable_slicing()
    model.eval()
    del ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, epoch


def generate_v12_all_seeds(force_regen=False):
    print("\n" + "=" * 80)
    print(" PHASE 2A: LDM v12 5-SEED PAIRED REGENERATION (FP32, BS=8, 100 DDIM STEPS) ")
    print("=" * 80, flush=True)

    if not os.path.exists(V12_CKPT_PATH):
        print(f"[SKIP] LDM v12 checkpoint not found at {V12_CKPT_PATH}. Skipping Phase 2A.", flush=True)
        return

    v12_sha256 = get_sha256(V12_CKPT_PATH)
    transform_gen = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    young_files = sorted([f for f in os.listdir(TEST_YOUNG) if f.lower().endswith(('.jpg', '.png'))])
    senes_files = sorted([f for f in os.listdir(TEST_SENES) if f.lower().endswith(('.jpg', '.png'))])

    young_tensors = [transform_gen(Image.open(os.path.join(TEST_YOUNG, f)).convert('RGB')) for f in young_files]
    senes_tensors = [transform_gen(Image.open(os.path.join(TEST_SENES, f)).convert('RGB')) for f in senes_files]

    model, v12_epoch = load_v12_model()

    for seed in SEEDS:
        seed_dir = os.path.join(root_dir, 'results', 'generated', 'seed_sweep', f'seed_{seed}')
        aging_dir = os.path.join(seed_dir, 'aging')
        rejuv_dir = os.path.join(seed_dir, 'rejuv')
        manifest_path = os.path.join(seed_dir, 'manifest.json')

        # Check if already freshly generated under paired FP32 BS=8 protocol
        if not force_regen and os.path.exists(manifest_path):
            try:
                with open(manifest_path, 'r', encoding='utf-8') as mf:
                    mdata = json.load(mf)
                if (mdata.get('ckpt_sha256') == v12_sha256 and
                        mdata.get('batch_size') == BATCH_SIZE and
                        mdata.get('precision') == 'fp32' and
                        mdata.get('jpeg_quality') == BC.OUTPUT_JPEG_QUALITY and
                        mdata.get('decoder') == BC.VAE_DECODER and
                        len(os.listdir(aging_dir)) == len(young_files) and
                        len(os.listdir(rejuv_dir)) == len(senes_files)):
                    print(f"[*] V12 Seed {seed} already generated with verified manifest. Skipping generation.", flush=True)
                    continue
            except Exception:
                pass

        if force_regen:
            if os.path.exists(aging_dir):
                shutil.rmtree(aging_dir)
            if os.path.exists(rejuv_dir):
                shutil.rmtree(rejuv_dir)
        os.makedirs(aging_dir, exist_ok=True)
        os.makedirs(rejuv_dir, exist_ok=True)

        t0 = time.time()
        print(f"\n[*] Generating V12 Seed {seed} | Aging (N={len(young_files)}) & Rejuvenation (N={len(senes_files)})...", flush=True)

        # 1. Aging (Young -> Senescent, target=1)
        set_seed(seed)
        n_batches_a = (len(young_files) + BATCH_SIZE - 1) // BATCH_SIZE
        t_dir_a = time.time()
        done_batches_a = 0
        for b_idx, i in enumerate(range(0, len(young_files), BATCH_SIZE)):
            b_files = young_files[i:i + BATCH_SIZE]
            if not force_regen and not any(stale(os.path.join(aging_dir, f), BC.OUTPUT_JPEG_QUALITY) for f in b_files):
                with torch.no_grad():
                    _ = torch.randn((len(b_files), 4, 64, 64), device=DEVICE)
                    _ = torch.randn((len(b_files), 4, 64, 64), device=DEVICE)
                continue
            b_tensor = torch.stack(young_tensors[i:i + BATCH_SIZE]).to(DEVICE)
            with torch.no_grad():
                fakes = model.translate(
                    b_tensor,
                    target_labels=torch.tensor([1] * len(b_files), device=DEVICE),
                    strength=AGING_STRENGTH,
                    num_steps=DDIM_STEPS,
                    guidance_scale=AGING_CFG,
                    use_ema=True
                )
            for f, fake in zip(b_files, fakes):
                save_jpeg(fake.float().cpu().clamp(0, 1), os.path.join(aging_dir, f), BC.OUTPUT_JPEG_QUALITY)
            del b_tensor, fakes
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            done_batches_a += 1
            if b_idx == 0 or (b_idx + 1) % 5 == 0 or (b_idx + 1) == n_batches_a:
                el = time.time() - t_dir_a
                rate = el / max(1, done_batches_a)
                eta = rate * (n_batches_a - (b_idx + 1))
                print(f"  [Seed {seed} Aging Batch {b_idx + 1}/{n_batches_a}] {rate:.1f}s/batch | ETA: {eta:.0f}s", flush=True)

        # 2. Rejuvenation (Senescent -> Young, target=0)
        set_seed(seed)
        n_batches_r = (len(senes_files) + BATCH_SIZE - 1) // BATCH_SIZE
        t_dir_r = time.time()
        done_batches_r = 0
        for b_idx, i in enumerate(range(0, len(senes_files), BATCH_SIZE)):
            b_files = senes_files[i:i + BATCH_SIZE]
            if not force_regen and not any(stale(os.path.join(rejuv_dir, f), BC.OUTPUT_JPEG_QUALITY) for f in b_files):
                with torch.no_grad():
                    _ = torch.randn((len(b_files), 4, 64, 64), device=DEVICE)
                    _ = torch.randn((len(b_files), 4, 64, 64), device=DEVICE)
                continue
            b_tensor = torch.stack(senes_tensors[i:i + BATCH_SIZE]).to(DEVICE)
            with torch.no_grad():
                fakes = model.translate(
                    b_tensor,
                    target_labels=torch.tensor([0] * len(b_files), device=DEVICE),
                    strength=REJUV_STRENGTH,
                    num_steps=DDIM_STEPS,
                    guidance_scale=REJUV_CFG,
                    use_ema=True
                )
            for f, fake in zip(b_files, fakes):
                save_jpeg(fake.float().cpu().clamp(0, 1), os.path.join(rejuv_dir, f), BC.OUTPUT_JPEG_QUALITY)
            del b_tensor, fakes
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            done_batches_r += 1
            if b_idx == 0 or (b_idx + 1) % 5 == 0 or (b_idx + 1) == n_batches_r:
                el = time.time() - t_dir_r
                rate = el / max(1, done_batches_r)
                eta = rate * (n_batches_r - (b_idx + 1))
                print(f"  [Seed {seed} Rejuv Batch {b_idx + 1}/{n_batches_r}] {rate:.1f}s/batch | ETA: {eta:.0f}s", flush=True)

        manifest = {
            'model': 'LDM_v12_LPIPS',
            'ckpt_path': os.path.abspath(V12_CKPT_PATH),
            'ckpt_filename': os.path.basename(V12_CKPT_PATH),
            'ckpt_sha256': v12_sha256,
            'ckpt_epoch': v12_epoch,
            'seed': seed,
            'batch_size': BATCH_SIZE,
            'ddim_steps': DDIM_STEPS,
            'precision': 'fp32',
            'deterministic': True,
            'jpeg_quality': BC.OUTPUT_JPEG_QUALITY,
            'decoder': BC.VAE_DECODER,
            'aging_params': {'strength': AGING_STRENGTH, 'cfg': AGING_CFG, 'n_total': len(young_files)},
            'rejuv_params': {'strength': REJUV_STRENGTH, 'cfg': REJUV_CFG, 'n_total': len(senes_files)},
        }
        with open(manifest_path, 'w', encoding='utf-8') as mf:
            json.dump(manifest, mf, indent=2)

        print(f"[OK] V12 Seed {seed} completed in {time.time() - t0:.1f}s (manifest saved).", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def make_v16_args(seed, out_dir, progressive=True, fixed_passage_control=False):
    return argparse.Namespace(
        direction='both',
        ckpt=V16_CKPT_PATH,
        split='test',
        out_dir=out_dir,
        all=True,
        n_samples=None,
        batch_size=BATCH_SIZE,
        seed=seed,
        rejuv_strength=REJUV_STRENGTH,
        rejuv_cfg=REJUV_CFG,
        aging_strength=AGING_STRENGTH,
        aging_cfg=AGING_CFG,
        rejuv_start_strength=0.35,
        aging_start_strength=0.35,
        rejuv_start_cfg=2.0,
        aging_start_cfg=2.0,
        progressive=progressive,
        fixed_passage_control=fixed_passage_control,
        precision='fp32',
        calibrate_input=True,
        traj_mode='proportional',
        ddim_steps=DDIM_STEPS,
        match_v12_cohort=False,
        n_steps=5,
        delta_step=1.0,
        min_passage=V16_REJUV_P,
        max_passage=V16_AGING_P,
        skip_generation=False
    )


def _traj_done(traj_dir, pref):
    """A finished trajectory folder made with the current output format and decoder (12.26); older ones are redone."""
    summary, manifest = os.path.join(traj_dir, f'{pref}_trajectory_summary.csv'), os.path.join(traj_dir, 'manifest.json')
    if not (os.path.exists(summary) and os.path.exists(manifest)):
        return False
    m = json.load(open(manifest, encoding='utf-8'))
    return m.get('jpeg_quality') == BC.OUTPUT_JPEG_QUALITY and m.get('decoder') == BC.VAE_DECODER


def generate_v16_all_seeds():
    print("\n" + "=" * 80)
    print(" PHASE 2B: LDM v16 STAGE 2 (VAL-SELECTED, src/benchmark_config.py) 5-SEED PAIRED EVALUATION ")
    print("=" * 80, flush=True)

    for seed in SEEDS:
        out_dir = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', f'selected_seed{seed}')
        args = make_v16_args(seed=seed, out_dir=out_dir, progressive=True, fixed_passage_control=False)
        for d in ['rejuvenation', 'aging']:
            dir_name = 'rejuvenation_trajectory' if d == 'rejuvenation' else 'aging_trajectory'
            pref = 'rejuvenation' if d == 'rejuvenation' else 'aging'
            traj_dir = os.path.join(out_dir, dir_name)

            if _traj_done(traj_dir, pref):
                print(f"[*] V16 Seed {seed} {d} already fully completed (summary CSV verified). Skipping.", flush=True)
                continue

            if os.path.exists(traj_dir):
                print(f"[*] Resuming partial trajectory directory for V16 Seed {seed} {d}...", flush=True)

            run_trajectory(d, args)


def generate_noprior_all_seeds():
    """No-prior ablation test (12.26): the v16 test protocol (5 seeds, same trajectories, same settings) with the
    ablation's own val-selected checkpoint and targets (benchmark_config.NOPRIOR_*, written by the q95 selection)."""
    assert BC.NOPRIOR_CKPT and BC.NOPRIOR_AGING_P is not None, "run the q95 no-prior selection first"
    for seed in SEEDS:
        out_dir = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', f'noprior_seed{seed}')
        args = make_v16_args(seed=seed, out_dir=out_dir, progressive=True, fixed_passage_control=False)
        args.ckpt, args.min_passage, args.max_passage = BC.NOPRIOR_CKPT, BC.NOPRIOR_REJUV_P, BC.NOPRIOR_AGING_P
        for d in ['rejuvenation', 'aging']:
            dir_name = 'rejuvenation_trajectory' if d == 'rejuvenation' else 'aging_trajectory'
            pref = 'rejuvenation' if d == 'rejuvenation' else 'aging'
            if _traj_done(os.path.join(out_dir, dir_name), pref):
                print(f"[*] No-prior seed {seed} {d} already completed. Skipping.", flush=True)
                continue
            run_trajectory(d, args)


def evaluate_5seed_master_table():
    print("\n" + "=" * 80)
    print(" PHASE 2C: UNIFIED 5-SEED MASTER BENCHMARK (V12 vs V16 STAGE 2 CLEAN) ")
    print("=" * 80, flush=True)

    has_v12 = all(
        os.path.isdir(os.path.join(root_dir, 'results', 'generated', 'seed_sweep', f'seed_{s}', 'rejuv'))
        and os.path.isdir(os.path.join(root_dir, 'results', 'generated', 'seed_sweep', f'seed_{s}', 'aging'))
        for s in SEEDS
    )
    has_v16 = all(
        os.path.isdir(os.path.join(root_dir, 'results', 'v16_stage2_evaluation', f'selected_seed{s}', 'rejuvenation_trajectory', 'gen_step5'))
        and os.path.isdir(os.path.join(root_dir, 'results', 'v16_stage2_evaluation', f'selected_seed{s}', 'aging_trajectory', 'gen_step5'))
        for s in SEEDS
    )

    if not has_v12 and not has_v16:
        print("[SKIP] Neither V12 nor V16 5-seed directories are complete yet. Skipping metrics table.", flush=True)
        return

    print(f"[*] Detected 5-seed cohorts: LDM_v12={has_v12} | LDM_v16_Stage2={has_v16}", flush=True)

    # Load ResNet-18 v2.5 & PassageClock v3.5 judges
    cls_resnet = Classifier(output_size=2).to(DEVICE)
    cls_resnet.load_state_dict(torch.load(CLASSIFIER_CKPT, map_location=DEVICE))
    cls_resnet.eval()
    imnet_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    imnet_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    clock_model, clock_meta = load_passage_clock(get_default_v3_5_ckpt(root_dir), device=DEVICE)

    @torch.no_grad()
    def eval_resnet_folder(folder, target_cls):
        files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        tensors = torch.stack([TF.to_tensor(Image.open(f).convert('RGB')) for f in files])
        correct = 0
        confs = []
        for i in range(0, len(tensors), 32):
            b = tensors[i:i + 32].to(DEVICE)
            g = (b - imnet_mean) / imnet_std
            probs = F.softmax(cls_resnet(g), dim=1)
            preds = torch.argmax(probs, dim=1)
            correct += (preds == target_cls).sum().item()
            confs.extend(probs[:, target_cls].cpu().numpy().tolist())
        return (correct / len(files)) * 100.0, float(np.mean(confs)) * 100.0

    def eval_passage_folder(folder):
        files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        tensors = torch.stack([TF.to_tensor(Image.open(f).convert('RGB')) for f in files])
        preds = predict_passages(clock_model, tensors, device=DEVICE, bs=48, meta=clock_meta)
        return float(np.mean(preds))

    real_y_mean_p = eval_passage_folder(TEST_YOUNG)
    real_s_mean_p = eval_passage_folder(TEST_SENES)
    print(f"[*] Real Test Baseline PassageClock v3.5: Young={real_y_mean_p:.2f}P | Senescent={real_s_mean_p:.2f}P", flush=True)

    # Load InceptionV3 once for exact Dual-Class FID
    block_idx = fid_score.InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    inc_model = fid_score.InceptionV3([block_idx]).to(DEVICE).eval()

    young_ref = sorted([os.path.join(TEST_YOUNG, f) for f in os.listdir(TEST_YOUNG) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    senes_ref = sorted([os.path.join(TEST_SENES, f) for f in os.listdir(TEST_SENES) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    mu_y, sig_y = fid_score.calculate_activation_statistics(young_ref, inc_model, batch_size=32, dims=2048, device=DEVICE, num_workers=0)
    mu_s, sig_s = fid_score.calculate_activation_statistics(senes_ref, inc_model, batch_size=32, dims=2048, device=DEVICE, num_workers=0)

    def eval_fids_folder(folder):
        files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        mu, sig = fid_score.calculate_activation_statistics(files, inc_model, batch_size=32, dims=2048, device=DEVICE, num_workers=0)
        fid_y = float(fid_score.calculate_frechet_distance(mu, sig, mu_y, sig_y))
        fid_s = float(fid_score.calculate_frechet_distance(mu, sig, mu_s, sig_s))
        return fid_y, fid_s

    rows = []
    evaluated_models = []
    if has_v12:
        evaluated_models.append('LDM_v12')
    if has_v16:
        evaluated_models.append('LDM_v16_Stage2_Ep150')

    for seed in SEEDS:
        msg_parts = [f"  [Seed {seed}]"]
        if has_v12:
            v12_base = os.path.join(root_dir, 'results', 'generated', 'seed_sweep', f'seed_{seed}')
            v12_rejuv_dir = os.path.join(v12_base, 'rejuv')
            v12_aging_dir = os.path.join(v12_base, 'aging')

            v12_r_fidy, v12_r_fids = eval_fids_folder(v12_rejuv_dir)
            v12_r_acc, v12_r_conf = eval_resnet_folder(v12_rejuv_dir, target_cls=1)
            v12_r_p = eval_passage_folder(v12_rejuv_dir)

            v12_a_fidy, v12_a_fids = eval_fids_folder(v12_aging_dir)
            v12_a_acc, v12_a_conf = eval_resnet_folder(v12_aging_dir, target_cls=0)
            v12_a_p = eval_passage_folder(v12_aging_dir)

            rows.append({
                'Model': 'LDM_v12',
                'Seed': seed,
                'Rejuv_FID_vs_Young': round(v12_r_fidy, 2),
                'Rejuv_FID_vs_Senes': round(v12_r_fids, 2),
                'Rejuv_ResNet_Acc_pct': round(v12_r_acc, 2),
                'Rejuv_ResNet_Conf_pct': round(v12_r_conf, 2),
                'Rejuv_Passage_Mean': round(v12_r_p, 2),
                'Rejuv_Delta_P': round(v12_r_p - real_s_mean_p, 2),
                'Aging_FID_vs_Senes': round(v12_a_fids, 2),
                'Aging_FID_vs_Young': round(v12_a_fidy, 2),
                'Aging_ResNet_Acc_pct': round(v12_a_acc, 2),
                'Aging_ResNet_Conf_pct': round(v12_a_conf, 2),
                'Aging_Passage_Mean': round(v12_a_p, 2),
                'Aging_Delta_P': round(v12_a_p - real_y_mean_p, 2),
            })
            msg_parts.append(f"V12 Rejuv FID={v12_r_fidy:.2f} (Acc={v12_r_acc:.1f}%, dP={v12_r_p - real_s_mean_p:+.2f}) | V12 Aging FID={v12_a_fids:.2f} (Acc={v12_a_acc:.1f}%, dP={v12_a_p - real_y_mean_p:+.2f})")

        if has_v16:
            v16_base = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', f'selected_seed{seed}')
            v16_rejuv_s5 = os.path.join(v16_base, 'rejuvenation_trajectory', 'gen_step5')
            v16_aging_s5 = os.path.join(v16_base, 'aging_trajectory', 'gen_step5')

            v16_r_fidy, v16_r_fids = eval_fids_folder(v16_rejuv_s5)
            v16_r_acc, v16_r_conf = eval_resnet_folder(v16_rejuv_s5, target_cls=1)
            v16_r_p = eval_passage_folder(v16_rejuv_s5)

            v16_a_fidy, v16_a_fids = eval_fids_folder(v16_aging_s5)
            v16_a_acc, v16_a_conf = eval_resnet_folder(v16_aging_s5, target_cls=0)
            v16_a_p = eval_passage_folder(v16_aging_s5)

            rows.append({
                'Model': 'LDM_v16_Stage2_Ep150',
                'Seed': seed,
                'Rejuv_FID_vs_Young': round(v16_r_fidy, 2),
                'Rejuv_FID_vs_Senes': round(v16_r_fids, 2),
                'Rejuv_ResNet_Acc_pct': round(v16_r_acc, 2),
                'Rejuv_ResNet_Conf_pct': round(v16_r_conf, 2),
                'Rejuv_Passage_Mean': round(v16_r_p, 2),
                'Rejuv_Delta_P': round(v16_r_p - real_s_mean_p, 2),
                'Aging_FID_vs_Senes': round(v16_a_fids, 2),
                'Aging_FID_vs_Young': round(v16_a_fidy, 2),
                'Aging_ResNet_Acc_pct': round(v16_a_acc, 2),
                'Aging_ResNet_Conf_pct': round(v16_a_conf, 2),
                'Aging_Passage_Mean': round(v16_a_p, 2),
                'Aging_Delta_P': round(v16_a_p - real_y_mean_p, 2),
            })
            msg_parts.append(f"V16 Rejuv FID={v16_r_fidy:.2f} (Acc={v16_r_acc:.1f}%, dP={v16_r_p - real_s_mean_p:+.2f}) | V16 Aging FID={v16_a_fids:.2f} (Acc={v16_a_acc:.1f}%, dP={v16_a_p - real_y_mean_p:+.2f})")

        print(" || ".join(msg_parts), flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', '5seed_benchmark_v12_vs_v16_clean.csv')
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Compute summary stats (Mean ± Std)
    summary_rows = []
    metric_cols = [c for c in df.columns if c not in ('Model', 'Seed')]
    for model_name in evaluated_models:
        sub = df[df['Model'] == model_name]
        s_row = {'Model': model_name}
        for mc in metric_cols:
            vals = sub[mc].values
            s_row[f'{mc}_Mean'] = round(float(np.mean(vals)), 2)
            s_row[f'{mc}_Std'] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 2)
        summary_rows.append(s_row)

    df_sum = pd.DataFrame(summary_rows)
    sum_csv = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', '5seed_summary_mean_std_v12_vs_v16.csv')
    df_sum.to_csv(sum_csv, index=False)

    print("\n" + "=" * 80)
    print(" 5-SEED SUMMARY (MEAN ± SAMPLE STD ACROSS N=5 SEEDS) ")
    print("=" * 80)
    for s_row in summary_rows:
        print(f"\nModel: {s_row['Model']}")
        print(
            f"  Rejuvenation -> FID_vs_Young: {s_row['Rejuv_FID_vs_Young_Mean']:.2f} ± {s_row['Rejuv_FID_vs_Young_Std']:.2f} | "
            f"FID_vs_Senes: {s_row['Rejuv_FID_vs_Senes_Mean']:.2f} ± {s_row['Rejuv_FID_vs_Senes_Std']:.2f} | "
            f"ResNet Acc: {s_row['Rejuv_ResNet_Acc_pct_Mean']:.2f}% ± {s_row['Rejuv_ResNet_Acc_pct_Std']:.2f}% | "
            f"Delta P: {s_row['Rejuv_Delta_P_Mean']:+.2f} ± {s_row['Rejuv_Delta_P_Std']:.2f}"
        )
        print(
            f"  Aging        -> FID_vs_Senes: {s_row['Aging_FID_vs_Senes_Mean']:.2f} ± {s_row['Aging_FID_vs_Senes_Std']:.2f} | "
            f"FID_vs_Young: {s_row['Aging_FID_vs_Young_Mean']:.2f} ± {s_row['Aging_FID_vs_Young_Std']:.2f} | "
            f"ResNet Acc: {s_row['Aging_ResNet_Acc_pct_Mean']:.2f}% ± {s_row['Aging_ResNet_Acc_pct_Std']:.2f}% | "
            f"Delta P: {s_row['Aging_Delta_P_Mean']:+.2f} ± {s_row['Aging_Delta_P_Std']:.2f}"
        )

    del cls_resnet, clock_model, inc_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def run_phase3_ablations():
    print("\n" + "=" * 80)
    print(" PHASE 3: TRAJECTORY CONTROL ABLATIONS (SEED 2026) ")
    print("=" * 80, flush=True)

    # Control 1: Fixed Strength/CFG (--no_progressive), varying target passage P (20% -> 100%)
    out_ctrl1 = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', 'selected_ablation_seed2026_fixed_strength_cfg')
    args_ctrl1 = make_v16_args(seed=2026, out_dir=out_ctrl1, progressive=False, fixed_passage_control=False)
    for d in ['rejuvenation', 'aging']:
        dir_name = 'rejuvenation_trajectory' if d == 'rejuvenation' else 'aging_trajectory'
        pref = 'rejuvenation' if d == 'rejuvenation' else 'aging'
        traj_dir = os.path.join(out_ctrl1, dir_name)
        if _traj_done(traj_dir, pref):
            print(f"[*] Ablation Control 1 (Fixed Strength/CFG) {d} already completed. Skipping.", flush=True)
            continue
        if os.path.exists(traj_dir):
            print(f"[*] Resuming partial Ablation Control 1 trajectory directory ({d})...", flush=True)
        run_trajectory(d, args_ctrl1)

    # Control 2: Fixed Target Passage (--fixed_passage_control), progressive Strength/CFG (0.35/2.0 -> endpoint)
    out_ctrl2 = os.path.join(root_dir, 'results', 'v16_stage2_evaluation', 'selected_ablation_seed2026_fixed_passage')
    args_ctrl2 = make_v16_args(seed=2026, out_dir=out_ctrl2, progressive=True, fixed_passage_control=True)
    for d in ['rejuvenation', 'aging']:
        dir_name = 'rejuvenation_trajectory' if d == 'rejuvenation' else 'aging_trajectory'
        pref = 'rejuvenation' if d == 'rejuvenation' else 'aging'
        traj_dir = os.path.join(out_ctrl2, dir_name)
        if _traj_done(traj_dir, pref):
            print(f"[*] Ablation Control 2 (Fixed Passage) {d} already completed. Skipping.", flush=True)
            continue
        if os.path.exists(traj_dir):
            print(f"[*] Resuming partial Ablation Control 2 trajectory directory ({d})...", flush=True)
        run_trajectory(d, args_ctrl2)


if __name__ == '__main__':
    prevent_windows_sleep()
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['all', 'v12', 'v16', 'v16_full', 'metrics', 'ablation', 'noprior'],
                        default='all')
    parser.add_argument('--force_v12', action='store_true', default=False)
    cli_args = parser.parse_args()

    if cli_args.phase in ('all', 'v12'):
        generate_v12_all_seeds(force_regen=cli_args.force_v12)
    if cli_args.phase in ('all', 'v16', 'v16_full'):
        generate_v16_all_seeds()
    if cli_args.phase in ('all', 'v16_full', 'metrics'):
        evaluate_5seed_master_table()
    if cli_args.phase in ('all', 'v16_full', 'ablation'):
        run_phase3_ablations()
    if cli_args.phase == 'noprior':  # only on request: needs the q95 no-prior selection (benchmark_config.NOPRIOR_*)
        generate_noprior_all_seeds()

