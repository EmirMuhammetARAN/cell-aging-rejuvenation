"""Unified one-click inference and evaluation launcher for processed_v5 models."""

import argparse
import ctypes
import datetime
import glob
import os
import subprocess
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(ROOT_DIR, "results", "inference_v5_run.log")


def prevent_windows_sleep():
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_AWAYMODE_REQUIRED = 0x00000040
        res = ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
        )
        if res != 0:
            print("[*] Windows sleep/standby prevention activated.", flush=True)
    except Exception as exc:
        print(f"[!] Could not activate Windows sleep prevention: {exc}", flush=True)


def query_gpu_vram():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 2:
        return None
    return int(float(parts[0])), int(float(parts[1]))


def check_or_wait_for_gpu(vram_limit_mb: int, wait_for_gpu: bool, poll_sec: int = 60, settle_sec: int = 30):
    info = query_gpu_vram()
    if info is None:
        print("[!] nvidia-smi unavailable; skipping VRAM guard.", flush=True)
        return

    used_mb, total_mb = info
    print(f"[GPU 0] Active VRAM usage: {used_mb} / {total_mb} MiB (guard limit: {vram_limit_mb} MiB)", flush=True)
    if used_mb <= vram_limit_mb:
        return

    if not wait_for_gpu:
        print(
            f"\n[ABORT] GPU 0 has {used_mb} MiB VRAM in use (> {vram_limit_mb} MiB limit).\n"
            "Another training or GPU workload appears to be running.\n"
            "Pass --wait_for_gpu to wait automatically, or --force to override.",
            flush=True,
        )
        sys.exit(2)

    print(
        f"[*] Waiting for background GPU training to finish (polling every {poll_sec}s until VRAM <= {vram_limit_mb} MiB)...",
        flush=True,
    )
    while True:
        time.sleep(poll_sec)
        info = query_gpu_vram()
        if info is None:
            break
        used_mb, total_mb = info
        if used_mb <= vram_limit_mb:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"[{ts}] GPU VRAM dropped to {used_mb} / {total_mb} MiB. Settling {settle_sec}s to confirm GPU is free...",
                flush=True,
            )
            time.sleep(settle_sec)
            info2 = query_gpu_vram()
            if info2 is None or info2[0] <= vram_limit_mb:
                print(f"[*] GPU confirmed free ({info2[0] if info2 else 0} MiB). Resuming inference pipeline!", flush=True)
                break


def detect_checkpoints():
    cg_ckpts = sorted(glob.glob(os.path.join(ROOT_DIR, "checkpoints", "cyclegan", "cyclegan_v2_epoch_*.pth")))
    cut_ckpts = sorted(glob.glob(os.path.join(ROOT_DIR, "checkpoints", "cut", "cut_epoch_*.pth")))
    v12_ckpt = os.path.join(ROOT_DIR, "checkpoints", "ldm", "checkpoint_v12_v5_data_lpips_last.pt")
    v16_ckpt = os.path.join(ROOT_DIR, "checkpoints", "ldm", "best_model_v16_stage2_msc.pt")
    return {
        "has_cyclegan": len(cg_ckpts) > 0,
        "has_cut": len(cut_ckpts) > 0,
        "has_v12": os.path.exists(v12_ckpt),
        "has_v16": os.path.exists(v16_ckpt),
        "n_cyclegan_ckpts": len(cg_ckpts),
        "n_cut_ckpts": len(cut_ckpts),
    }


def build_steps(mode: str, ckpt_state: dict):
    py = sys.executable
    steps = []

    if ckpt_state["has_cyclegan"]:
        done_marker = os.path.join(
            ROOT_DIR, "results", "generated", "cyclegan_v2_sweep", "cyclegan_v2_val_sweep_metrics.json"
        )
        steps.append((
            "CycleGAN v2 Validation Epoch Sweep",
            [py, "-u", "src/inference/cyclegan/sweep_epochs_v2.py", "--split", "val"],
            done_marker,
        ))
    else:
        print("[SKIP] No CycleGAN v2 checkpoints found; skipping CycleGAN sweep.", flush=True)

    if ckpt_state["has_cut"]:
        done_marker = os.path.join(ROOT_DIR, "results", "generated", "cut_sweep", "cut_sweep_metrics.json")
        steps.append((
            "CUT GAN Validation Epoch Sweep",
            [py, "-u", "src/inference/cut/sweep_epochs.py", "--split", "val"],
            done_marker,
        ))

    if ckpt_state["has_v16"]:
        done_marker = os.path.join(
            ROOT_DIR, "results", "v16_stage2_evaluation", "best_model_v16_stage2_msc", "v16_stage2_msc_report.md"
        )
        steps.append((
            "LDM v16 Stage 2 Diagnostics (Noise2Img + SDEdit)",
            [py, "-u", "src/inference/ldm/eval_v16_stage2_msc.py", "--split", "test"],
            done_marker,
        ))

        if mode == "full":
            phase = "all" if ckpt_state["has_v12"] else "v16_full"
            steps.append((
                f"LDM Paired 5-Seed & Phase 3 Ablation ({phase})",
                [py, "-u", "src/inference/ldm/eval_v12_v16_5seed_paired.py", "--phase", phase],
                None,
            ))
        else:
            steps.append((
                "LDM v16 Stage 2 Fast 5-Step Trajectory (Seed 2026)",
                [
                    py,
                    "-u",
                    "src/inference/ldm/eval_v16_trajectory.py",
                    "--all",
                    "--seed",
                    "2026",
                    "--out_dir",
                    os.path.join("results", "v16_stage2_evaluation", "epoch_150_clean_seed2026"),
                ],
                None,
            ))
    else:
        print("[SKIP] best_model_v16_stage2_msc.pt not found; skipping LDM v16 inference.", flush=True)

    if ckpt_state["has_cyclegan"] or ckpt_state["has_cut"]:
        done_marker = (
            os.path.join(ROOT_DIR, "results", "generated", "gan_seed_sweep_results.json")
            if not ckpt_state["has_cut"]
            else None
        )
        steps.append((
            "GAN 5-Seed Test Benchmark (auto)",
            [py, "-u", "src/inference/seed_sweep_gans.py", "--models", "auto"],
            done_marker,
        ))

    steps.append((
        "Table 4.3 Structural Preservation Metrics (SSIM & LPIPS)",
        [py, "-u", "src/inference/eval_table4_3.py", "--split", "test"],
        None,
    ))
    return steps


def log_line(log_file, msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


def run_step(log_file, idx: int, total: int, label: str, cmd: list, done_marker: str = None, force_rerun: bool = False):
    if not force_rerun and done_marker and os.path.exists(done_marker):
        log_line(log_file, f"=== SKIP ({idx}/{total}) {label}: already completed ({done_marker}) ===")
        return

    log_line(log_file, f"=== START ({idx}/{total}) {label}: {' '.join(cmd)} ===")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_file.write(line)
        log_file.flush()

    rc = proc.wait()
    log_line(log_file, f"=== END ({idx}/{total}) {label} (exit={rc}) ===")
    if rc != 0:
        raise RuntimeError(f"Step {idx}/{total} ({label}) failed with exit code {rc}")


def parse_args():
    p = argparse.ArgumentParser(description="One-click processed_v5 inference and evaluation runner")
    p.add_argument("--mode", choices=["full", "fast"], default="full", help="full = 5-seed + ablations; fast = Seed 2026 trajectory")
    p.add_argument("--force", action="store_true", help="Bypass busy-GPU VRAM guard")
    p.add_argument("--wait_for_gpu", action="store_true", help="Poll every 60s until GPU VRAM <= vram_limit_mb, then start/resume automatically")
    p.add_argument("--rerun_completed", action="store_true", help="Re-run steps even if their output summary file already exists")
    p.add_argument("--dry_run", action="store_true", help="Print planned steps and exit 0 without touching GPU")
    p.add_argument("--vram_limit_mb", type=int, default=3000, help="Abort/wait if active GPU VRAM usage exceeds this limit (MiB)")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt_state = detect_checkpoints()
    steps = build_steps(args.mode, ckpt_state)

    print("=" * 80)
    print(f"  PROCESSED_V5 ONE-CLICK INFERENCE RUNNER | mode={args.mode} | dry_run={args.dry_run}")
    print("=" * 80)
    print(
        f"Detected checkpoints: CycleGAN={ckpt_state['has_cyclegan']} ({ckpt_state['n_cyclegan_ckpts']}) | "
        f"CUT={ckpt_state['has_cut']} ({ckpt_state['n_cut_ckpts']}) | "
        f"LDM_v12={ckpt_state['has_v12']} | LDM_v16={ckpt_state['has_v16']}"
    )
    print(f"Planned steps ({len(steps)}):")
    for idx, (label, cmd, done_marker) in enumerate(steps, 1):
        status = " [DONE -> WILL SKIP]" if (not args.rerun_completed and done_marker and os.path.exists(done_marker)) else ""
        print(f"  {idx}. {label}{status}\n     -> {' '.join(cmd)}")

    if args.dry_run:
        print("\n[DRY RUN] Exiting without running GPU inference.")
        return

    prevent_windows_sleep()
    if not args.force:
        check_or_wait_for_gpu(args.vram_limit_mb, wait_for_gpu=args.wait_for_gpu)
    else:
        print("[!] --force enabled: bypassing busy-GPU VRAM safety guard.", flush=True)

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as log_file:
        log_line(log_file, f"Runner started (mode={args.mode}, pid={os.getpid()})")
        for idx, (label, cmd, done_marker) in enumerate(steps, 1):
            run_step(log_file, idx, len(steps), label, cmd, done_marker=done_marker, force_rerun=args.rerun_completed)
        log_line(log_file, f"All {len(steps)} inference steps completed cleanly.")


if __name__ == "__main__":
    main()
