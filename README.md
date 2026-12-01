# Label-Free Single-Cell MSC Aging & Rejuvenation Translation

Codebase and experimental evaluation suite for bidirectional cellular aging and rejuvenation translation in bright-field mesenchymal stem cell (MSC) microscopy (`512×512`) under a strictly disjoint, zero-leakage source-image-level (field-of-view) benchmark (`data/processed_v5`).

---

## Key Contributions

1. **Zero-Leakage Source-Image-Disjoint Benchmark (`data/processed_v5`):**
   - `train`: `6,193` crops (`3,885` young / `2,308` senescent; `47` gold + `179` pseudo-labelled source images)
   - `val`: `346` crops (`217` young / `129` senescent; `19` disjoint gold source images) — used exclusively for epoch/model selection
   - `test`: `672` crops (`338` young / `334` senescent; `30` disjoint gold source images) — frozen held-out cohort with verified zero cross-split source-image/MD5 overlap
2. **Four Generative Models Compared Fairly on Identical Splits & Hardware (RTX 4080):**
   - **CUT GAN** (Epoch 170 val-selected) — PatchNCE unpaired translation
   - **CycleGAN v2** (Epoch 10 val-selected) — cycle-consistent ResNet GAN
   - **LDM v12** (Epoch 300: 250 base + 50 latent L1/LPIPS fine-tuning) — discrete class-conditioned SDEdit
   - **LDM v16 Stage 2 MSC** (Epoch 150, fibroblast Stage 1 prior → continuous pseudo-passage MSC fine-tuning with neutral background masking) — continuous 5-step trajectory control
3. **Dual Independent Evaluators (`processed_v5/test`, N = 672):**
   - **Classifier v2.5 (`ResNet-18`):** Test RGB Accuracy `88.39%`, Balanced ACC `88.42%`, ROC-AUC `0.9657` (Val ACC `90.17%`, ROC-AUC `0.9747`)
   - **PassageClock v3.5 (`ConvNeXt-Small`):** Fibroblast HFB14 Spearman `ρ = 0.8654` (`r = 0.8834`); MSC Test ROC-AUC `0.8966`, Mean Passage Young `4.28P` vs Senescent `22.28P` (`ΔP = +18.00`, Mann-Whitney `p = 4.02e-71`)
4. **4-Shield Biophysical & XAI Validation Suite:**
   - **Shield 1:** Mask R-CNN cellular morphometry (surface area, ΔArea, Change Density Index CDI, KS alignment)
   - **Shield 2:** Eroded intracellular cytoplasmic Shannon entropy & Haralick GLCM contrast/homogeneity
   - **Shield 3:** Hierarchical LayerCAM (ResNet-18 Layers 3+4) spatial grounding vs Mask R-CNN masks
   - **Shield 4:** Cellular polarity, isoperimetric circularity, and fusiform spindle restoration

> **Scope Disclaimer:** All metrics quantify bright-field image-level phenotypic consistency, distributional alignment (FID), and downstream biophysical/morphometric shifts on held-out single-cell crops; they do **not** claim molecular wet-lab validation of cellular rejuvenation.

---

## Benchmark Summary (`processed_v5/test`, N = 672)

### 1. 5-Seed Phenotypic Translation & Table 4.3 Structural Preservation
*(Seeds `[42, 1024, 2026, 7777, 9999]`; GANs are deterministic `L1 = 0.0`, LDMs are stochastic; Table 4.3 SSIM/LPIPS evaluated at Seed `2026`)*

| Model (Val-Selected) | Rejuv ACC ↑ | Rejuv FID ↓ | Rejuv ΔP | Aging ACC ↑ | Aging FID ↓ | Aging ΔP | SSIM ↑ (Ag / Rj) | LPIPS ↓ (Ag / Rj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CUT GAN (Ep 170)** | 59.28% | **50.73** | -13.11 | 87.57% | **47.29** | +13.35 | **0.9009** / 0.8999 | 0.2226 / 0.2328 |
| **CycleGAN v2 (Ep 10)** | 82.04% | 57.66 | -16.60 | 92.60% | 57.76 | +11.33 | 0.8982 / **0.9011** | **0.1910** / **0.2177** |
| **LDM v12 (Ep 300)** | 85.81% ± 2.69% | 54.91 ± 1.18 | -20.40 ± 0.18 | 89.94% ± 1.26% | 48.40 ± 1.76 | **+9.50 ± 0.41** | 0.7942 / 0.8137 | 0.4089 / 0.3804 |
| **LDM v16 Stage 2 (Ep 150, Step 5)** | **93.65% ± 1.89%** | 64.26 ± 1.83 | **-20.93 ± 0.19** | **94.02% ± 0.82%** | 61.83 ± 1.36 | +3.87 ± 0.20 | 0.7882 / 0.8149 | 0.4143 / 0.3817 |

Continuous passage-control diagnostics for **LDM v16 Stage 2**: Noise2Img Spearman `r = 1.000`, SDEdit Aging `r = 0.943`, SDEdit Rejuvenation `r = 1.000`.

### 2. 4-Shield Biophysical & XAI Validation (`Seed 2026`, N = 672)
*(Real test controls: Young Area `35,319 px`, Circ `0.1142`, Entropy `4.693 bits`; Senescent Area `69,328 px`, Circ `0.1973`, Entropy `3.967 bits`)*

| Model | Shield 1: ΔArea (Ag / Rj) | Shield 1: CDI (Ag / Rj) | Shield 2: ΔEntropy (Ag / Rj) | Shield 3: LayerCAM Hit / Energy | Shield 4: ΔCirc (Ag / Rj) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CycleGAN v2 (Ep 10)** | +51.2% / -54.0% | 2.56x / 1.97x | -0.605 / +0.597 | 85.07% / 34.77% | +0.0543 / -0.0503 |
| **CUT GAN (Ep 170)** | +96.3% / -42.3% | 2.76x / 1.89x | -0.422 / **+0.722** | 83.18% / 38.63% | +0.0341 / **-0.0651** |
| **LDM v12 (Ep 300)** | +136.1% / -51.2% | **3.01x** / 2.37x | **-0.723** / +0.578 | **90.75%** / **41.16%** | **+0.0829** / -0.0434 |
| **LDM v16 Stage 2 (Ep 150)** | +115.6% / **-57.0%** | 2.88x / **2.40x** | -0.588 / +0.642 | 89.85% / 38.69% | +0.0235 / -0.0505 |

---

## Fairness Protocol (identical across all four models)

| Setting | CUT | CycleGAN | LDM v12 | LDM v16 |
| :--- | :---: | :---: | :---: | :---: |
| Train / val / test data | `processed_v5` | `processed_v5` | `processed_v5` | `processed_v5` (+ fibroblast Stage 1) |
| Resolution | 512×512 | 512×512 | 512×512 | 512×512 |
| Training seed / DataLoader workers | 2026 / 4 | 2026 / 4 | 2026 / 4 | 2026 / 4 |
| Training precision | fp16 AMP | fp16 AMP | bf16 AMP | bf16 AMP |
| Checkpoint selection | val sweep, same rule | val sweep, same rule | val sweep, same rule | val sweep, same rule |
| Inference precision | FP32, no TF32, deterministic cuDNN | same | same | same |
| SDEdit strength / CFG (aging, rejuv) | — | — | 0.75 / 4.0, 0.65 / 3.5 | 0.75 / 4.0, 0.65 / 3.5 |
| DDIM steps | — | — | 100 | 100 |

Selection rule (all models): `min(mean val FID)` among epochs with overall val accuracy ≥ 75% and both directions ≥ 60%.
Architecture-specific hyper-parameters (learning rate, epochs, batch size, losses) follow each method's standard recipe and are
not forced to be equal. Mixed-precision training is reported as-is.

## Independent Evaluation & Statistics

* **Independent PassageClock** (`src/training/classifier/train_passage_clock_indep_densenet.py`): DenseNet-121 trained on fibroblasts only
  (held-out donor hFB13, no MSC data, never used to label or train any generator). PassageClock v3.5 produced LDM v16's pseudo-passage
  labels, so v3.5-based ΔP for v16 is circular and reported only as a secondary metric.
* **Image-level statistics** (`src/evaluation/image_level_stats_v5.py`): the 672 test crops come from 30 source images; all CIs and
  paired tests use a cluster bootstrap over source images. Adds KID (Inception and DINOv2).
* **Trajectory control** (`src/evaluation/trajectory_stats_v16.py`): v16 trajectories under dynamic (passage + strength ramp),
  fixed-strength (passage only) and fixed-passage (strength only) control, scored by the independent clock.
* **Fibroblast-prior ablation**: `python -u src/training/ldm/train_v16_stage2_msc.py --base_ckpt none --exp_name v16_stage2_msc_noprior`.

## Repository Structure

```text
cell-aging-rejuvenation/
├── models/
│   ├── classifier/                 # ResNet-18 binary judge & ConvNeXt PassageClock
│   ├── cut/                        # CUT generator & PatchNCE contrastive modules
│   ├── cyclegan/                   # CycleGAN ResNet generator & PatchGAN discriminator
│   └── ldm/                        # CellLDM (v12), CellLDM_v16, and dataset loaders
├── src/
│   ├── data/                       # Parsing, cropping, zero-leakage v5 split builder
│   ├── training/                   # Classifier, CycleGAN, CUT, and LDM v12/v16 trainers
│   ├── inference/                  # Val sweeps, 5-seed benchmarks, Table 4.3, v16 trajectory
│   ├── evaluation/                 # Mask R-CNN cache extractor + 4-Shield & panel suite
│   ├── demo/app.py                 # Interactive Gradio demo
│   └── utils/                      # Shared path/checkpoint helpers
├── run_inference_v5.bat            # Windows wrapper for full processed_v5 inference
├── requirements.txt
└── setup.py
```

---

## Usage

### Installation

```bash
git clone https://github.com/EmirMuhammetARAN/cell-aging-rejuvenation.git
cd cell-aging-rejuvenation
pip install -r requirements.txt
pip install -e .
```

### Key Pipeline Commands

```bash
# 1. Dry-run and execute unified processed_v5 inference (val sweeps, 5-seed benchmarks, Table 4.3)
python -u src/inference/run_inference_v5.py --mode full --dry_run
python -u src/inference/run_inference_v5.py --mode full

# 2. Extract Mask R-CNN single-cell masks (in venv_mrcnn with TF 2.10)
.\venv_mrcnn\Scripts\python.exe -u src/evaluation/mrcnn_mask_extractor.py --target all

# 3. Run 4-Shield biophysical & XAI validation + publication panels
python -u src/evaluation/shield1_morphometry.py --mode all
python -u src/evaluation/shield2_texture.py
python -u src/evaluation/shield3_layercam.py --target all
python -u src/evaluation/shield4_polarity.py
python -u src/evaluation/shield_panels.py

# 4. Launch interactive Gradio demo
python src/demo/app.py
```

*Note:* Datasets (`data/`), checkpoints (`checkpoints/`), Mask R-CNN weights (`checkpoints/mrcnn/mask_rcnn_object_0800.h5` or `--weights`), and generated figures (`results/`) are excluded from Git tracking via `.gitignore`.

---

## License

See [LICENSE](LICENSE).
