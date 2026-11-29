# -*- coding: utf-8 -*-
"""
Biological Validation Suite (4-Shield Evaluation) for Cell Aging & Rejuvenation
===============================================================================
Unified processed_v5 evaluation modules:
  1. mrcnn_mask_extractor.py : Mask R-CNN single-cell segmentation cache extractor
  2. shield1_morphometry.py  : Morphometrics, difference maps, CDI & population alignment
  3. shield2_texture.py      : Cytoplasmic texture, Shannon entropy & Haralick GLCM contrast
  4. shield3_layercam.py     : Hierarchical LayerCAM & Mask R-CNN spatial grounding
  5. shield4_polarity.py     : Cellular polarity, circularity & spindle restoration
  6. shield_panels.py        : 6-panel 300 DPI publication matrix (exemplars vs failure modes)
"""

from .shield1_morphometry import compute_morphometrics, compute_difference_map
from .shield2_texture import compute_shannon_entropy, extract_cytoplasmic_texture
from .shield3_layercam import HierarchicalLayerCAM, compute_alignment_metrics, create_composite_overlay

__all__ = [
    "compute_morphometrics",
    "compute_difference_map",
    "compute_shannon_entropy",
    "extract_cytoplasmic_texture",
    "HierarchicalLayerCAM",
    "compute_alignment_metrics",
    "create_composite_overlay",
]
