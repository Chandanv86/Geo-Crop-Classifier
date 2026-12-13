"""
Merge the downloaded label sources into ONE training table with a common crop legend and season.

Sources (all CC-BY unless noted; see external_data/*/ metadata for attribution):
  agrifieldnet  — UP/RJ/OD/BR field polygons (Radiant Earth & IDinsight 2022, CC-BY-4.0)
  rdm           — WorldCereal RDM public collections: Pakistan ADB rabi 2022-23 / kharif 2023 surveys,
                  IFPRI northern-India wheat 2018, WorldCereal global validation (South Asia part), Sri Lanka
                  (Nepal CIMMYT is excluded: licence "Other", no usage terms)
  cropharvest   — India crop / non-crop points (CC-BY-SA-4.0) -> only "non_crop" is used (share-alike!)

Output: external_data/labels_harmonized.parquet with
  sample_id, source, label, season (rabi|kharif), year (harvest year), window_start, window_end, geometry
and a per-source/per-class count printout.

Subsampling: big point surveys are capped per (source, season, label), preferring samples from dense
0.1-degree cells so the openEO extraction needs few jobs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

E = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/Projects/worldcereal-india-platform/external_data")
CAP_PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 800

# WorldCereal legend label_full -> our label (None = drop)
EWOC_MAP = {
    "wheat_unspecified": "wheat", "winter_wheat_unspecified": "wheat",
    "rapeseed_rape_unspecified": "mustard", "mustard_unspecified": "mustard",
    "chick_peas": "gram", "lentil_unspecified": "lentil", "egyptian_clover": "berseem",
    "sugar_cane": "sugarcane", "maize_unspecified": "maize", "rice": "rice", "cotton": "cotton",
    "potatoes_unspecified": "potato", "sesame": "sesame", "sorghum_unspecified": "sorghum",
    "millet_unspecified": "millet", "onions_unspecified": "vegetable", "not_cultivated_fallow_unspecified": "fallow",
    "built_up_unspecified": "non_crop", "open_water_unspecified": "non_crop", "shrubland_unspecified": "non_crop",
    "bare_sparsely_vegetated_unspecified": "non_crop", "trees_unspecified": "non_crop",
    "grasslands_unspecified": "non_crop", "non_cropland_incl_perennial": "non_crop",
    "non_cropland_herbaceous_unspecified": "non_crop", "trees_mixed_deciduous": "non_crop",
}
AFN_MAP = {"wheat": "wheat", "mustard": "mustard", "lentil": "lentil", "fallow": "fallow", "green_pea": "pea",
           "sugarcane": "sugarcane", "garlic": "vegetable", "maize": "maize", "gram": "gram",
           "coriander": "vegetable", "potato": "potato", "berseem": "berseem", "rice": "rice"}
KHARIF = {"rice", "cotton", "sesame", "sorghum", "millet"}


def windows(season: str, year: int):
    """year = harvest year of the season."""
    if season == "rabi":
        return f"{year - 1}-09-01", f"{year}-06-01"
    return f"{year}-04-01", f"{year + 1}-01-01"


def cap(df: gpd.GeoDataFrame, n: int, seed=0) -> gpd.GeoDataFrame:
    if len(df) <= n:
        return df
    c = df.geometry.representative_point()
    cell = np.floor(c.x / 0.1).astype(int).astype(str) + "_" + np.floor(c.y / 0.1).astype(int).astype(str)
    dens = cell.map(cell.value_counts())
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(df)), -dens.values))
    return df.iloc[order[:n]]


def main() -> int:
    leg = pd.read_csv(E / "rdm" / "WorldCereal_LC_CT_legend_latest.csv", sep=";", encoding="utf-8-sig")
    code2name = dict(zip(leg["ewoc_code"].str.replace("-", "").astype("int64"), leg["label_full"]))
    rows = []

    # --- AgriFieldNet (season/year set later from the season test; default rabi 2022) ---
    afn = gpd.read_parquet(E / "agrifieldnet" / "agrifieldnet_samples.parquet")
    afn_year = int(sys.argv[3]) if len(sys.argv) > 3 else 2022
    afn = afn.assign(source="agrifieldnet", label=afn.crop.map(AFN_MAP))
    afn["season"] = np.where(afn.label.isin(KHARIF), "kharif", "rabi")
    afn["year"] = np.where(afn.season == "kharif", afn_year - 1, afn_year)
    rows.append(afn[["sample_id", "source", "label", "season", "year", "geometry"]])

    # --- RDM collections ---
    rdm_sets = {
        "2023_pak_adbrabi_point_110": ("rabi", 2023),
        "2023_pak_adbkharif_point_110": ("kharif", 2023),
        "2018_ind_cgiargardian_point_110": ("rabi", 2018),
        "2021_glo_ewocval_poly_111": (None, 2021),
        "2021_lka_faowapor1_poly_111": ("rabi", 2021),     # Sri Lanka maha/yala ~ handled as seasons
        "2021_lka_faowapor2_poly_111": ("kharif", 2021),
    }
    for cid, (season, year) in rdm_sets.items():
        g = gpd.read_parquet(E / "rdm" / f"{cid}.parquet").to_crs(4326)
        c = g.geometry.representative_point()
        g = g[(c.x > 66) & (c.x < 98) & (c.y > 5) & (c.y < 38)]
        g = g.assign(label=g.ewoc_code.astype("int64").map(code2name).map(EWOC_MAP)).dropna(subset=["label"])
        if season is None:
            vt = pd.to_datetime(g.valid_time)
            g["season"] = np.where(vt.dt.month.between(5, 11), "kharif", "rabi")
            g["year"] = np.where((g.season == "rabi") & (vt.dt.month >= 9), vt.dt.year + 1, vt.dt.year)
        else:
            g["season"], g["year"] = season, year
        sid = g["sample_id"] if "sample_id" in g else g.get("ID", pd.Series(range(len(g)), index=g.index)).astype(str)
        g = g.assign(sample_id="RDM_" + cid[:20] + "_" + sid.astype(str).str[-12:], source="rdm:" + cid)
        rows.append(g[["sample_id", "source", "label", "season", "year", "geometry"]])

    # --- CropHarvest: India non-crop only (crop points carry no crop type) ---
    ch = gpd.read_file(E / "cropharvest" / "labels.geojson")
    ch = ch[(ch.lon > 68) & (ch.lon < 97.5) & (ch.lat > 8) & (ch.lat < 37) & (ch.is_crop == 0)]
    ch = gpd.GeoDataFrame(ch, geometry=gpd.points_from_xy(ch.lon, ch.lat), crs=4326)
    yr = pd.to_datetime(ch.collection_date).dt.year.clip(2017, 2023)
    ch = ch.assign(sample_id="CH_" + ch["index"].astype(str), source="cropharvest", label="non_crop",
                   season="rabi", year=yr.values)
    rows.append(ch[["sample_id", "source", "label", "season", "year", "geometry"]])

    allg = gpd.GeoDataFrame(pd.concat(rows, ignore_index=True), crs=4326)
    allg = allg.drop_duplicates("sample_id")
    # cap big point surveys
    parts = []
    for (src, season, label), grp in allg.groupby(["source", "season", "label"]):
        parts.append(cap(grp, CAP_PER_CLASS) if src.startswith("rdm:2023_pak") else grp)
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    w = [windows(s, int(y)) for s, y in zip(out.season, out.year)]
    out["window_start"] = [a for a, _ in w]
    out["window_end"] = [b for _, b in w]
    out.to_parquet(E / "labels_harmonized.parquet")
    print(f"total samples: {len(out)}")
    print(pd.crosstab(out.label, [out.season]).to_string())
    print(out.groupby(["source", "season", "year"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
