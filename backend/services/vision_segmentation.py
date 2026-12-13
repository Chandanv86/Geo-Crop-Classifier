"""
Wall-to-wall field delineation for an AOI / village (POST /api/segment-village).

Pipeline (all on one mosaic, so fields are never cut at tile borders):
  1. Mosaic the zoom-18 satellite tiles covering the AOI and resample to a
     working resolution (~1.1 m/px by default).
  2. Exclusion mask: settlements (high local texture) and roads (Sato ridges).
  3. Seeds: Felzenszwalb over-segmentation, then hierarchical Region-Adjacency-
     Graph merging. Score = distance of mean (L, a, b, texture) + mean edge
     strength along the shared border, so a plain field that Felzenszwalb split
     into pieces becomes one region, but it does not leak into same-coloured
     scrub (texture differs) or into the next field (a bund edge separates them).
     Regions that are textured AND irregular (scrub, tree belts) are dropped.
  4. SAM 2.1 refinement (if available): each seed is turned into a prompt
     (an interior point + its padded bounding box). SAM returns the field mask,
     which follows the real bund instead of colour noise. Overlaps are resolved
     by SAM's predicted IoU. Seeds SAM cannot explain keep their merged shape.
  5. Regularisation: morphological cleanup, Douglas-Peucker simplification
     (~2 m for SAM masks, ~4 m for colour regions), and snapping to the minimum rotated rectangle / convex hull when
     the field is already close to that shape (most Indian fields are
     quadrilaterals), then overlap removal between neighbours.

Env:
  AOI_SEGMENTER       auto (default) | sam2 | classical
  SAM_MAX_WINDOWS     max 1024-px SAM windows per request in auto mode (default 6)
  AOI_WORKING_MPP     working resolution in metres/pixel (default 1.1)
  SAM2_CHECKPOINT_PATH / SAM2_AOI_CONFIG / ENABLE_GPU   SAM 2.1 model settings
CPU cost: ~18 s per 1024-px SAM window (+~1 s per 8 prompts); GPU is ~20x faster.
"""
from __future__ import annotations

import io
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely.affinity
import shapely.geometry
import shapely.ops
from PIL import Image
from rasterio.features import shapes
from scipy import ndimage as ndi
from skimage import graph as skgraph
from skimage.color import rgb2gray, rgb2lab
from skimage.filters import sato
from skimage.morphology import closing as binary_closing, opening as binary_opening, dilation, disk
from skimage.segmentation import felzenszwalb

from backend.services.imagery_service import imagery_service

logger = logging.getLogger("vision_segmentation")

ZOOM = 18
TILE = 256
MIN_FIELD_M2 = 300.0
MAX_FIELD_M2 = 60000.0
RAG_MERGE_THRESHOLD = 6.0    # (Lab + texture) distance + edge term below which neighbours merge
EDGE_WEIGHT = 2.0            # weight of mean border edge strength in the merge score
TEXTURE_SCALE = 150.0        # local-std (0-1 grey) -> Lab-like units
SETTLEMENT_STD = 0.075       # local grey std above which a pixel is settlement-like texture
FIELD_MAX_TEXTURE = 0.025    # median local std above which a region is scrub/trees, not a field...
TEXTURED_FIELD_SOLIDITY = 0.85  # ...unless it is compact (ploughed / row-crop fields are textured but rectangular)
SAM_MIN_SCORE = 0.70
SAM_MIN_SEED_IOU = 0.30
SIMPLIFY_M = 2.0             # Douglas-Peucker tolerance for SAM masks (m)
SIMPLIFY_CLASSICAL_M = 4.0   # ... and for colour-merged regions (noisier edges)
RECT_SNAP_RATIO = 0.88       # area(poly) / area(min rotated rectangle)
HULL_SNAP_RATIO = 0.95       # area(poly) / area(convex hull)


# ---------------------------------------------------------------------------
# Web-Mercator helpers (global pixel coordinates at ZOOM)
# ---------------------------------------------------------------------------
def _latlon_to_tile(lat: float, lon: float, zoom: int = ZOOM):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def _tile_to_bounds(x: int, y: int, zoom: int = ZOOM):
    n = 2.0 ** zoom
    lon_min = x / n * 360.0 - 180.0
    lon_max = (x + 1.0) / n * 360.0 - 180.0
    lat_max = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    lat_min = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1.0) / n))))
    return lon_min, lat_min, lon_max, lat_max


def _gpx_to_lonlat(gx, gy, zoom: int = ZOOM):
    size = TILE * 2.0 ** zoom
    lon = gx / size * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * np.asarray(gy) / size))))
    return lon, lat


def _lonlat_to_gpx(lon, lat, zoom: int = ZOOM):
    size = TILE * 2.0 ** zoom
    lat_r = np.radians(lat)
    gx = (np.asarray(lon) + 180.0) / 360.0 * size
    gy = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / np.pi) / 2.0 * size
    return gx, gy


def _metres_per_native_px(lat: float, zoom: int = ZOOM) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / (2.0 ** zoom)


# ---------------------------------------------------------------------------
# 1. Mosaic
# ---------------------------------------------------------------------------
def _build_mosaic(village_poly) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    minx, miny, maxx, maxy = village_poly.bounds
    tx_min, ty_max = _latlon_to_tile(miny, minx)
    tx_max, ty_min = _latlon_to_tile(maxy, maxx)
    nx, ny = tx_max - tx_min + 1, ty_max - ty_min + 1
    mosaic = np.zeros((ny * TILE, nx * TILE, 3), dtype=np.uint8)
    valid = np.zeros((ny * TILE, nx * TILE), dtype=bool)
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            if not village_poly.intersects(shapely.geometry.box(*_tile_to_bounds(tx, ty))):
                continue
            data = imagery_service.fetch_live_tile(tx, ty, ZOOM)
            if not data:
                continue
            try:
                img = np.array(Image.open(io.BytesIO(data)).convert("RGB").resize((TILE, TILE)))
            except Exception as e:  # noqa: BLE001
                logger.warning("Bad tile %s,%s: %s", tx, ty, e)
                continue
            r0, c0 = (ty - ty_min) * TILE, (tx - tx_min) * TILE
            mosaic[r0:r0 + TILE, c0:c0 + TILE] = img
            valid[r0:r0 + TILE, c0:c0 + TILE] = True
    if not valid.any():
        return None, {}

    lat_mid = (miny + maxy) / 2.0
    native_mpp = _metres_per_native_px(lat_mid)
    target_mpp = float(os.getenv("AOI_WORKING_MPP", "1.1"))
    f = max(1.0, target_mpp / native_mpp)
    if f > 1.01:
        h, w = int(round(mosaic.shape[0] / f)), int(round(mosaic.shape[1] / f))
        mosaic = np.array(Image.fromarray(mosaic).resize((w, h), Image.BILINEAR))
        valid = np.array(Image.fromarray(valid.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
    geo = {
        "gx0": tx_min * TILE, "gy0": ty_min * TILE,   # global native pixel of mosaic (0, 0)
        "factor": f,                                    # native pixels per working pixel
        "mpp": native_mpp * f,                          # metres per working pixel
    }
    geo["valid"] = valid
    return mosaic, geo


def _px_to_lonlat_fn(geo):
    def fn(c, r, z=None):
        gx = geo["gx0"] + np.asarray(c) * geo["factor"]
        gy = geo["gy0"] + np.asarray(r) * geo["factor"]
        return _gpx_to_lonlat(gx, gy)
    return fn


def _lonlat_to_px_fn(geo):
    def fn(lon, lat, z=None):
        gx, gy = _lonlat_to_gpx(lon, lat)
        return (gx - geo["gx0"]) / geo["factor"], (gy - geo["gy0"]) / geo["factor"]
    return fn


# ---------------------------------------------------------------------------
# 2-3. Exclusion mask and seeds
# ---------------------------------------------------------------------------
def _local_std(gray: np.ndarray, mpp: float, metres: float = 6.0) -> np.ndarray:
    win = max(3, int(round(metres / mpp)) | 1)
    mean = ndi.uniform_filter(gray, size=win)
    mean_sq = ndi.uniform_filter(gray ** 2, size=win)
    return np.sqrt(np.maximum(0.0, mean_sq - mean ** 2))


def _exclusion_mask(arr: np.ndarray, mpp: float) -> np.ndarray:
    gray = rgb2gray(arr)
    settlement = _local_std(gray, mpp) > SETTLEMENT_STD
    settlement = binary_opening(settlement, disk(1))              # isolated textured pixels are not villages
    ridges = sato(gray, sigmas=[0.8 / mpp * 1.5, 0.8 / mpp * 3.0], black_ridges=False)
    roads = ridges > (ridges.mean() + 2.0 * ridges.std())
    roads = dilation(roads, disk(1))
    return settlement | roads


def _boundary_stats(seg: np.ndarray, edge: np.ndarray):
    """Sum and pixel count of the edge map along every boundary between two segments."""
    sums: Dict[Tuple[int, int], float] = {}
    counts: Dict[Tuple[int, int], int] = {}
    for a, b, ea, eb in ((seg[:, :-1], seg[:, 1:], edge[:, :-1], edge[:, 1:]),
                         (seg[:-1, :], seg[1:, :], edge[:-1, :], edge[1:, :])):
        diff = a != b
        u = np.minimum(a[diff], b[diff]).astype(np.int64)
        v = np.maximum(a[diff], b[diff]).astype(np.int64)
        e = np.maximum(ea[diff], eb[diff])
        key = u * (int(seg.max()) + 1) + v
        uniq, inv = np.unique(key, return_inverse=True)
        s = np.bincount(inv, weights=e)
        c = np.bincount(inv)
        n = int(seg.max()) + 1
        for k, sk, ck in zip(uniq, s, c):
            pair = (int(k // n), int(k % n))
            sums[pair] = sums.get(pair, 0.0) + float(sk)
            counts[pair] = counts.get(pair, 0) + int(ck)
    return sums, counts


def _seed_regions(arr: np.ndarray, exclusion: np.ndarray, img_valid: np.ndarray,
                  in_aoi: np.ndarray, mpp: float) -> np.ndarray:
    """
    Felzenszwalb over-segmentation, then hierarchical RAG merging.

    Two neighbouring segments merge when
        ||mean(Lab, texture) difference|| + EDGE_WEIGHT * mean edge strength on their shared border
    is below RAG_MERGE_THRESHOLD. The texture channel keeps a smooth field from
    merging into tree-speckled scrub of the same colour; the border-edge term
    keeps two similarly coloured fields apart when a bund/edge runs between them.
    Merging is hierarchical (means are recomputed after each merge) so A~B~C
    chains cannot snowball. Road/settlement segments and imagery gaps are
    barriers, and no merge may exceed MAX_FIELD_M2.
    Regions must be mostly smooth (field-like) and at least half inside the AOI.
    Returns int labels, -1 = no field.
    """
    gray = rgb2gray(arr)
    tex = _local_std(gray, mpp)
    lab = rgb2lab(arr)
    feat = np.concatenate([lab, (tex * TEXTURE_SCALE)[..., None]], axis=-1)
    # Edge strength: gradient of lightly smoothed L channel, in Lab units per metre-ish
    L = ndi.gaussian_filter(lab[..., 0], 1.0)
    edge = np.hypot(ndi.sobel(L, 0), ndi.sobel(L, 1)) / 8.0

    min_px = max(20, int(40.0 / (mpp * mpp)))                     # ~40 m² minimum segment
    seg = felzenszwalb(arr, scale=150, sigma=0.8, min_size=min_px)
    n_seg = int(seg.max()) + 1
    idx = np.arange(n_seg)
    rag = skgraph.rag_mean_color(lab, seg, mode="distance")      # adjacency + pixel counts
    # replace the 3-channel colour stats with (L, a, b, texture)
    totals = np.stack([ndi.sum(feat[..., k], labels=seg, index=idx) for k in range(feat.shape[-1])], -1)
    for node in rag.nodes:
        rag.nodes[node]["total color"] = totals[node].copy()
        rag.nodes[node]["mean color"] = totals[node] / rag.nodes[node]["pixel count"]
    excl_frac = ndi.mean(exclusion.astype(float), labels=seg, index=idx)
    valid_frac = ndi.mean(img_valid.astype(float), labels=seg, index=idx)
    for node in rag.nodes:
        rag.nodes[node]["barrier"] = bool(excl_frac[node] > 0.5 or valid_frac[node] < 0.5)
    bsum, bcnt = _boundary_stats(seg, edge)
    max_px = MAX_FIELD_M2 / (mpp * mpp)

    def score(graph, a, b):
        e = graph[a][b]
        return float(np.linalg.norm(graph.nodes[a]["mean color"] - graph.nodes[b]["mean color"])
                     + EDGE_WEIGHT * e["bsum"] / max(e["bcnt"], 1))

    for u, v, d in rag.edges(data=True):
        key = (min(u, v), max(u, v))
        d["bsum"], d["bcnt"] = bsum.get(key, 0.0), bcnt.get(key, 0)
        if rag.nodes[u]["barrier"] or rag.nodes[v]["barrier"]:
            d["weight"] = np.inf
        else:
            d["weight"] = score(rag, u, v)

    def weight(graph, src, dst, n):
        # dst already holds the merged colour stats; combine border stats of src-n and dst-n.
        s = c = 0
        for a in (src, dst):
            if graph.has_edge(a, n):
                s += graph[a][n].get("bsum", 0.0)
                c += graph[a][n].get("bcnt", 0)
        nd, nn = graph.nodes[dst], graph.nodes[n]
        if nd["barrier"] or nn["barrier"] or nd["pixel count"] + nn["pixel count"] > max_px:
            return {"weight": np.inf, "bsum": s, "bcnt": c}
        w = float(np.linalg.norm(nd["mean color"] - nn["mean color"]) + EDGE_WEIGHT * s / max(c, 1))
        return {"weight": w, "bsum": s, "bcnt": c}

    def merge(graph, src, dst):
        g = graph.nodes
        g[dst]["total color"] += g[src]["total color"]
        g[dst]["pixel count"] += g[src]["pixel count"]
        g[dst]["mean color"] = g[dst]["total color"] / g[dst]["pixel count"]
        g[dst]["barrier"] = g[dst]["barrier"] or g[src]["barrier"]

    merged = skgraph.merge_hierarchical(seg, rag, thresh=RAG_MERGE_THRESHOLD, rag_copy=False,
                                        in_place_merge=True, merge_func=merge, weight_func=weight)
    labels = merged.astype(np.int32)
    li = np.arange(int(labels.max()) + 1)
    excl_frac = ndi.mean(exclusion.astype(float), labels=labels, index=li)
    valid_frac = ndi.mean(img_valid.astype(float), labels=labels, index=li)
    aoi_frac = ndi.mean(in_aoi.astype(float), labels=labels, index=li)
    tex_med = ndi.median(tex, labels=labels, index=li)
    keep = (excl_frac < 0.5) & (valid_frac > 0.9) & (aoi_frac >= 0.5)
    # Texture test: smooth regions are fields; textured ones only if field-shaped (compact).
    from skimage.measure import regionprops
    for rp in regionprops(labels + 1):
        lid = rp.label - 1
        if keep[lid] and tex_med[lid] >= FIELD_MAX_TEXTURE:
            keep[lid] = rp.area >= 50 and rp.solidity >= TEXTURED_FIELD_SOLIDITY and tex_med[lid] < SETTLEMENT_STD
    out = np.full(labels.shape, -1, dtype=np.int32)
    good = keep[labels] & ~exclusion
    out[good] = labels[good]
    return out


# ---------------------------------------------------------------------------
# 4. SAM 2.1
# ---------------------------------------------------------------------------
_sam_predictor = None
_sam_error: Optional[str] = None


def _get_sam_predictor():
    global _sam_predictor, _sam_error
    if _sam_predictor is not None or _sam_error is not None:
        return _sam_predictor
    try:
        import torch  # noqa: F401
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as e:  # noqa: BLE001
        _sam_error = f"sam2 not importable: {e}"
        return None
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ckpt = os.getenv("SAM2_CHECKPOINT_PATH", "models/sam2/sam2.1_hiera_large.pt")
    if not os.path.isabs(ckpt):
        ckpt = os.path.join(root, ckpt)
    cfg = os.getenv("SAM2_AOI_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")
    if not os.path.exists(ckpt):
        _sam_error = f"SAM2 checkpoint missing: {ckpt}"
        return None
    device = "cuda" if os.getenv("ENABLE_GPU", "false").lower() == "true" else "cpu"
    t = time.time()
    model = build_sam2(cfg, ckpt, device=device)
    _sam_predictor = SAM2ImagePredictor(model)
    logger.info("SAM 2.1 loaded on %s in %.1fs", device, time.time() - t)
    return _sam_predictor


def _sam_windows(h: int, w: int, size: int = 1024, overlap: int = 128):
    def starts(n):
        if n <= size:
            return [0]
        s = list(range(0, n - size, size - overlap))
        return s + [n - size]
    return [(r, c) for r in starts(h) for c in starts(w)]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def _sam_refine(arr: np.ndarray, seeds: np.ndarray, mpp: float, predictor) -> List[Dict[str, Any]]:
    """Return candidate masks [{mask (full-size bool), score, source}] from SAM prompted by seeds."""
    H, W = seeds.shape
    ids = np.unique(seeds[seeds >= 0])
    if len(ids) == 0:
        return []
    objs = ndi.find_objects(seeds + 1)  # index i-1 -> label i-1+... (labels shifted by +1)
    min_px = MIN_FIELD_M2 / (mpp * mpp)
    windows = _sam_windows(H, W)
    done = set()
    candidates = []
    for (r0, c0) in windows:
        r1, c1 = min(H, r0 + 1024), min(W, c0 + 1024)
        inner_r = (r0 + (64 if r0 > 0 else 0), r1 - (64 if r1 < H else 0))
        inner_c = (c0 + (64 if c0 > 0 else 0), c1 - (64 if c1 < W else 0))
        prompts = []
        for sid in ids:
            if sid in done:
                continue
            sl = objs[sid] if sid < len(objs) else None
            if sl is None:
                continue
            seed = seeds[sl] == sid
            if seed.sum() < min_px:
                continue
            dist = ndi.distance_transform_edt(seed)
            pr, pc = np.unravel_index(np.argmax(dist), dist.shape)
            pr, pc = pr + sl[0].start, pc + sl[1].start
            if not (inner_r[0] <= pr < inner_r[1] and inner_c[0] <= pc < inner_c[1]):
                continue
            pad = 3
            box = [max(c0, sl[1].start - pad), max(r0, sl[0].start - pad),
                   min(c1 - 1, sl[1].stop + pad), min(r1 - 1, sl[0].stop + pad)]
            prompts.append((sid, (pc - c0, pr - r0), [box[0] - c0, box[1] - r0, box[2] - c0, box[3] - r0]))
            done.add(sid)
        if not prompts:
            continue
        t = time.time()
        predictor.set_image(arr[r0:r1, c0:c1])
        logger.info("SAM window (%d,%d) %dx%d embedded in %.1fs, %d prompts",
                    r0, c0, r1 - r0, c1 - c0, time.time() - t, len(prompts))
        for k in range(0, len(prompts), 8):
            batch = prompts[k:k + 8]
            pts = np.array([[p[1]] for p in batch], dtype=np.float32)          # (B,1,2) x,y
            lbl = np.ones((len(batch), 1), dtype=np.int32)
            boxes = np.array([p[2] for p in batch], dtype=np.float32)         # (B,4)
            masks, scores, _ = predictor.predict(point_coords=pts, point_labels=lbl, box=boxes,
                                                 multimask_output=True)
            masks = np.asarray(masks).reshape(len(batch), -1, r1 - r0, c1 - c0) > 0
            scores = np.asarray(scores).reshape(len(batch), -1)
            for j, (sid, (px, py), _) in enumerate(batch):
                seed_full = seeds[r0:r1, c0:c1] == sid
                best, best_val = None, -1.0
                for m_i in range(masks.shape[1]):
                    m = masks[j, m_i]
                    lab_cc, _ = ndi.label(m)
                    cc = lab_cc[int(py), int(px)]
                    if cc == 0:
                        continue
                    m = lab_cc == cc
                    iou = _iou(m, seed_full)
                    val = float(scores[j, m_i]) * (0.5 + 0.5 * iou)
                    if val > best_val:
                        best, best_val, best_score, best_iou = m, val, float(scores[j, m_i]), iou
                if best is None or best_score < SAM_MIN_SCORE or best_iou < SAM_MIN_SEED_IOU:
                    continue
                full = np.zeros((H, W), dtype=bool)
                full[r0:r1, c0:c1] = best
                candidates.append({"mask": full, "score": best_score, "source": "sam2"})
    return candidates


# ---------------------------------------------------------------------------
# 5. Regularisation and vectorisation
# ---------------------------------------------------------------------------
def _mask_to_polygon(mask: np.ndarray, mpp: float, simplify_m: float = SIMPLIFY_M):
    """Clean a binary mask and return a regularised shapely Polygon in working-pixel coords."""
    rad = max(1, int(round(1.5 / mpp)))
    m = binary_opening(mask, disk(rad))
    m = binary_closing(m, disk(rad))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n == 0:
        return None, None
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    m = lab == (int(np.argmax(sizes)) + 1)
    rows, cols = np.nonzero(m)
    r0, c0 = rows.min(), cols.min()
    sub = m[r0:rows.max() + 1, c0:cols.max() + 1].astype(np.uint8)
    polys = [shapely.geometry.shape(g) for g, v in shapes(sub, mask=sub > 0) if v == 1]
    if not polys:
        return None, None
    poly = max(polys, key=lambda p: p.area)
    poly = shapely.geometry.Polygon(poly.exterior)  # holes already filled
    poly = shapely.affinity.translate(poly, xoff=c0, yoff=r0)
    simp = poly.simplify(simplify_m / mpp, preserve_topology=True)
    if simp.is_empty or simp.area <= 0:
        return None, None
    rect = poly.minimum_rotated_rectangle
    hull = poly.convex_hull
    if rect.area > 0 and poly.area / rect.area >= RECT_SNAP_RATIO:
        return rect, "rectangle"
    if hull.area > 0 and poly.area / hull.area >= HULL_SNAP_RATIO:
        return hull.simplify(simplify_m / mpp), "convex"
    return simp, "simplified"


def segment_vision_parcels(bbox_str: str, village_geometry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    t_start = time.time()
    try:
        minx, miny, maxx, maxy = map(float, bbox_str.split(","))
    except Exception as e:  # noqa: BLE001
        logger.error("Invalid bbox string %s: %s", bbox_str, e)
        return {"type": "FeatureCollection", "features": [], "metadata": {"error": str(e)}}
    minx, maxx = sorted((minx, maxx))
    miny, maxy = sorted((miny, maxy))

    village_poly = None
    if village_geometry:
        try:
            village_poly = shapely.geometry.shape(village_geometry)
            if not village_poly.is_valid:
                village_poly = village_poly.buffer(0)
            if village_poly.is_empty:
                village_poly = None
        except Exception as e:  # noqa: BLE001
            logger.debug("Failed to parse village_geometry: %s", e)
    if village_poly is None:
        village_poly = shapely.geometry.box(minx, miny, maxx, maxy)

    arr, geo = _build_mosaic(village_poly)
    if arr is None:
        return {"type": "FeatureCollection", "features": [],
                "metadata": {"error": "No imagery tiles could be fetched for this AOI"}}
    mpp = geo["mpp"]
    H, W = arr.shape[:2]

    # Restrict work to the AOI polygon.
    to_px = _lonlat_to_px_fn(geo)
    aoi_px = shapely.ops.transform(to_px, village_poly)
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine
    in_aoi = geometry_mask([aoi_px.__geo_interface__], out_shape=(H, W), transform=Affine.identity(), invert=True)
    valid = geo["valid"] & in_aoi

    exclusion = _exclusion_mask(arr, mpp)
    img_valid = geo["valid"]
    seeds = _seed_regions(arr, exclusion, img_valid, in_aoi, mpp)

    # Decide engine.
    mode = os.getenv("AOI_SEGMENTER", "auto").lower()
    n_windows = len(_sam_windows(H, W))
    predictor = None
    if mode in ("auto", "sam2"):
        if mode == "auto" and n_windows > int(os.getenv("SAM_MAX_WINDOWS", "6")):
            logger.info("AOI needs %d SAM windows (> limit); using classical engine", n_windows)
        else:
            predictor = _get_sam_predictor()
            if predictor is None:
                logger.warning("SAM 2 unavailable (%s); using classical engine", _sam_error)

    candidates = _sam_refine(arr, seeds, mpp, predictor) if predictor is not None else []
    # Seed regions themselves are fallback candidates (lower priority than SAM).
    min_px = MIN_FIELD_M2 / (mpp * mpp)
    objs = ndi.find_objects(seeds + 1)
    for sid in np.unique(seeds[seeds >= 0]):
        sl = objs[sid]
        if sl is None:
            continue
        m = np.zeros((H, W), dtype=bool)
        m[sl] = seeds[sl] == sid
        if m.sum() >= min_px:
            candidates.append({"mask": m, "score": 0.0, "source": "rag_merge"})

    # Resolve overlaps in priority order (SAM by score first, then seeds).
    candidates.sort(key=lambda c: (c["source"] != "sam2", -c["score"]))
    owned = np.zeros((H, W), dtype=bool)
    accepted_polys: List[shapely.geometry.Polygon] = []
    features = []
    to_ll = _px_to_lonlat_fn(geo)
    stats = {"sam2": 0, "rag_merge": 0}
    for cand in candidates:
        m = cand["mask"] & img_valid & ~owned
        if m.sum() < 0.6 * cand["mask"].sum() or m.sum() < min_px:
            continue
        # Colour-region edges follow pixel noise, so they get a coarser simplification than SAM masks.
        poly, shape_kind = _mask_to_polygon(m, mpp, SIMPLIFY_M if cand["source"] == "sam2" else SIMPLIFY_CLASSICAL_M)
        if poly is None:
            continue
        # Remove overlap with already accepted (regularised) neighbours.
        for prev in accepted_polys:
            if poly.intersects(prev):
                poly = poly.difference(prev)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        area_m2 = poly.area * mpp * mpp
        if not (MIN_FIELD_M2 <= area_m2 <= MAX_FIELD_M2):
            continue
        minr = poly.minimum_rotated_rectangle
        edges = [shapely.geometry.Point(minr.exterior.coords[i]).distance(shapely.geometry.Point(minr.exterior.coords[i + 1]))
                 for i in range(2)]
        if max(edges) / max(min(edges), 1e-6) > 8.0:     # slivers along roads/canals
            continue
        owned |= m
        accepted_polys.append(poly)
        geom_ll = shapely.ops.transform(to_ll, poly)
        clipped = geom_ll.intersection(village_poly)
        if clipped.is_empty:
            continue
        if clipped.geom_type == "MultiPolygon":
            clipped = max(clipped.geoms, key=lambda g: g.area)
        if clipped.geom_type != "Polygon":
            continue
        frac = clipped.area / max(geom_ll.area, 1e-18)
        area_ha = round(area_m2 * frac / 10000.0, 3)
        idx = len(features) + 1
        stats[cand["source"]] += 1
        features.append({
            "type": "Feature",
            "id": f"KH_{idx:03d}",
            "geometry": shapely.geometry.mapping(clipped),
            "properties": {
                "parcel_id": f"KH_{idx:03d}",
                "khasra_no": f"V-{idx}",
                "area_ha": area_ha,
                "area_acres": round(area_ha * 2.471, 3),
                "area_bighas": round(area_ha * 3.95, 2),
                "model_tier": "SAM 2.1 (seed-prompted)" if cand["source"] == "sam2" else "Felzenszwalb + RAG merge",
                "sam_score": round(cand["score"], 3) if cand["source"] == "sam2" else None,
                "shape_regularisation": shape_kind,
                "source": "vision-delineator",
            },
        })

    total_area = sum(f["properties"]["area_ha"] for f in features)
    engine = "SAM 2.1 seed-prompted + regularised" if predictor is not None else "Felzenszwalb + RAG merge + regularised"
    logger.info("AOI segmentation: %d fields (%s) in %.1fs, %dx%d px at %.2f m/px",
                len(features), stats, time.time() - t_start, W, H, mpp)
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "total_parcels": len(features),
            "total_area_ha": round(total_area, 2),
            "engine": engine,
            "fields_by_source": stats,
            "working_resolution_m": round(mpp, 2),
            "elapsed_s": round(time.time() - t_start, 1),
        },
    }
