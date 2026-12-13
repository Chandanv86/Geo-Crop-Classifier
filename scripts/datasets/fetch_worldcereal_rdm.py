"""
Download public WorldCereal Reference Data Module (RDM) collections relevant to India.

No login needed: public collections expose a GeoParquet URL in their metadata.
API: https://ewoc-rdm-api.iiasa.ac.at  (docs: https://worldcereal.github.io/worldcereal-documentation/rdm/)

Writes to <out>/rdm/:
  {collection_id}.parquet           raw GeoParquet as published
  {collection_id}.metadata.json     provider, DOI, licence, etc. (kept for attribution)
  _collections.json                 summary of what was fetched

Usage: python scripts/datasets/fetch_worldcereal_rdm.py D:/Projects/worldcereal-india-platform/external_data
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

API = "https://ewoc-rdm-api.iiasa.ac.at"

# South-Asian collections with crop-type labels (agro-climatically close to North/Central India),
# plus the global validation sets (we keep only their South-Asia points later).
COLLECTIONS = [
    "2018_ind_cgiargardian_point_110",   # wheat, northern India (IFPRI smartphone pictures)
    "2023_pak_adbkharif_point_110",      # Pakistan kharif crop-type survey (ADB)
    "2023_pak_adbrabi_point_110",        # Pakistan rabi crop-type survey (ADB)
    "2023_npl_cimmyt_poly_110",          # Nepal (CIMMYT), terai is similar to Bihar/UP
    "2021_glo_ewocval_poly_111",         # WorldCereal global validation 2021
    "2022_glo_ewocval_poly_111",         # WorldCereal global validation 2022
    "2021_lka_faowapor1_poly_111",       # Sri Lanka (FAO WaPOR)
    "2021_lka_faowapor2_poly_111",
]


def main(out_root: str) -> int:
    out = Path(out_root) / "rdm"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    with httpx.Client(timeout=120, follow_redirects=True) as c:
        for cid in COLLECTIONS:
            info = c.get(f"{API}/collections/{cid}").json()
            meta = c.get(f"{API}/collections/{cid}/metadata/items").json()
            md = {m["name"].strip(":"): m["value"] for m in meta}
            (out / f"{cid}.metadata.json").write_text(json.dumps({"collection": info, "metadata": md}, indent=1),
                                                      encoding="utf-8")
            url = md.get("GeoParquetDownloadUrl")
            target = out / f"{cid}.parquet"
            if url and not target.exists():
                with c.stream("GET", url) as r:
                    r.raise_for_status()
                    with open(target, "wb") as f:
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
            lic = {k: v for k, v in md.items() if "licen" in k.lower() or "Licen" in v}
            summary.append({"collection_id": cid, "title": info.get("title"), "features": info.get("featureCount"),
                            "access": info.get("accessType"), "parquet": target.name if target.exists() else None,
                            "license_fields": lic})
            print(f"{cid}: {info.get('featureCount')} features, parquet={'ok' if target.exists() else 'missing'}, "
                  f"license={list(lic.values())[:2]}")
    (out / "_collections.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "external_data"))
