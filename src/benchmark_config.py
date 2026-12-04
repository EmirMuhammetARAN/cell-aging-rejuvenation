"""Single source of truth for the LDM checkpoints / v16 targets used by the frozen test benchmark.

All values were selected on the VALIDATION split only, with the 1-SE rule shared by all four models
(src/evaluation/selection_1se.py: among admissible candidates -- epochs: overall acc >= 75 and both
directions >= 60; v16 targets: target-class acc >= 60 -- keep those within 1 jackknife SE of the
lowest FID and choose the highest classifier accuracy):
  * v12 epoch                                    -> results/generated/ldm_val_sweep_matched
  * v16 target passages (aging P15.5, rejuv P2.0) -> results/generated/v16_target_val_sweep
  * v16 epoch at those targets                   -> results/generated/ldm_val_sweep_v16_target_selected
The pipeline's check_ldm_selection step stops if any value here differs from the val selection.
Strength / CFG / DDIM steps are identical for v12 and v16 (aging 0.75/4.0, rejuv 0.65/3.5, 100).
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CK = os.path.join(ROOT, "checkpoints", "ldm")

V12_EPOCH = 250
V12_CKPT = os.path.join(_CK, "checkpoint_v12_v5_data_epoch_250.pt")
V16_EPOCH = 120
V16_CKPT = os.path.join(_CK, "checkpoint_v16_stage2_msc_epoch_120.pt")
V16_AGING_P = 15.5
V16_REJUV_P = 2.0

AGING_STRENGTH, AGING_CFG = 0.75, 4.0
REJUV_STRENGTH, REJUV_CFG = 0.65, 3.5
DDIM_STEPS = 100

# Folder names of the regenerated v16 test outputs (seed-specific)
V16_RUN = "selected_seed{seed}"

# Final-round output settings (PROJE_GUNLUGU 12.17 / 12.19 / 12.21 / 12.26). Every generation script reads these (via
# src/utils/image_io.save_jpeg and models/ldm/vae_decoder.apply_benchmark_decoder). Outputs made before 4 Dec 2026
# used the original decoder and torchvision save_image (.jpg = PIL JPEG quality 75): archived, superseded.
VAE_DECODER = None  # None = original SD VAE decoder; else path of the adopted fine-tuned decoder (decoder pilot A)
OUTPUT_JPEG_QUALITY = 95  # = the real crops' format (PIL q95); user decision 4 Dec 2026 (PROJE_GUNLUGU 12.26); was 75

# No-prior ablation (v16 Stage 2 without the fibroblast prior, legacy labels; 12.12 / 12.26). Selected on val with the
# same rule and order as v16 (target sweep on its best-val-loss model -> epoch sweep at those targets) in the pipeline's
# q95 selection stage, which writes these values; None until then.
NOPRIOR_EPOCH = None
NOPRIOR_CKPT = None
NOPRIOR_AGING_P = None
NOPRIOR_REJUV_P = None
