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

# Final-round output settings (PROJE_GUNLUGU 12.17 / 12.19 / 12.21). New final-round scripts read these; the outputs
# produced so far used the original decoder and torchvision save_image (.jpg = PIL JPEG quality 75).
VAE_DECODER = None  # None = original SD VAE decoder; else path of the adopted fine-tuned decoder (decoder pilot A)
OUTPUT_JPEG_QUALITY = 75  # real crops are PIL quality 95; switch to 95 only by the user's decision (12.19)
