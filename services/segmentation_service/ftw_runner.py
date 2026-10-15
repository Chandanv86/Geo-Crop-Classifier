"""
FTW (Fields of The World) fallback runner — Tier 2 of the fallback chain.

IMPORTANT (see SAM2 deep-dive + PLAN.md Part 4.5): FTW does NOT include
India in its 24 training countries. This module runs the FTW pretrained
segmentation checkpoint ZERO-SHOT on India imagery. Expect lower accuracy
than SAM2 where SAM2 succeeds — this tier exists specifically for the cases
where SAM2's own confidence (predicted IoU) says it failed.

GAP (README Gap #6): requires cloning facebookresearch/ftw-baselines (or the
relevant fork) and downloading a released checkpoint. Fine-tuning this
checkpoint on even a small India-labeled dataset (per PLAN.md Part 4.5) is
a clearly-scoped, high-value follow-up task NOT done in this scaffold.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

FTW_CHECKPOINT_PATH = os.getenv("FTW_CHECKPOINT_PATH", "/models/ftw/ftw_2class_unet.ckpt")


@dataclass
class FTWResult:
    geojson_polygon: dict
    confidence: float  # NOTE: FTW's own confidence semantics differ from SAM2's
    # IoU head — treat this as lower-trust by default per Tier-2 status.


def segment_field_ftw(geotiff_path: str, click_lat: float, click_lon: float) -> FTWResult:
    """
    NOT IMPLEMENTED in this scaffold.

    Real implementation needs:
      1. `pip install` the ftw-baselines inference package (or vendor its
         inference script — it is not published as a pip package as of this
         writing, so check its repo's current install instructions).
      2. Load FTW_CHECKPOINT_PATH into their U-Net/segmentation-transformer
         model class.
      3. Run inference on the full geotiff (FTW models are typically
         semantic-segmentation, i.e. dense field/no-field classification
         over the whole tile, NOT point-prompted like SAM2) — then select
         the connected component containing (click_lat, click_lon).
      4. Vectorize that component the same way as sam2_runner._polygon_area_hectares.
    """
    raise NotImplementedError(
        "FTW fallback is a documented gap — see this module's docstring and "
        "README.md Gap #6. SAM2 (Tier 1) and the manual-draw fallback "
        "(Tier 4, implemented entirely in the frontend) are usable today; "
        "this Tier 2 stub and the Tier 3 classical-CV stub are the two "
        "pieces most worth implementing next."
    )
