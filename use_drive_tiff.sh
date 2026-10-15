#!/usr/bin/env bash
set -e

# ============================================================
FILE_ID="1y5iSsINJMrufv0ghNKvnVwsGTB2GSvX2"
RAW_TIF="/content/karnal_raw.tif"
OUT_TIF="/content/sample_field.tif"
# ============================================================

apt-get install -y -qq gdal-bin > /dev/null 2>&1
pip install -q gdown

echo "== Step 1: Downloading from Google Drive =="
gdown --id "$FILE_ID" -O "$RAW_TIF"

echo "== Step 2: Inspecting the file (CRS, resolution, bands) =="
gdalinfo "$RAW_TIF" | grep -E "Driver|Size is|Coordinate System|Pixel Size|Band [0-9]"

echo ""
echo "== Step 3: Checking CRS — reprojecting to EPSG:4326 if needed =="
CRS=$(gdalsrsinfo -o epsg "$RAW_TIF" 2>/dev/null | tail -1)
echo "Detected CRS: $CRS"

if [ "$CRS" == "EPSG:4326" ]; then
  echo "Already EPSG:4326 — copying as-is."
  cp "$RAW_TIF" "$OUT_TIF"
else
  echo "Reprojecting $CRS -> EPSG:4326"
  gdalwarp -q -t_srs EPSG:4326 -overwrite "$RAW_TIF" "$OUT_TIF"
fi

echo ""
echo "== Step 4: Checking band count (SAM2/rasterio pipeline expects 3-band RGB) =="
BANDS=$(gdalinfo "$OUT_TIF" | grep -c "^Band ")
echo "Band count: $BANDS"
if [ "$BANDS" -gt 3 ]; then
  echo "More than 3 bands found — extracting first 3 as RGB (adjust band order if colors look wrong)."
  gdal_translate -q -b 1 -b 2 -b 3 "$OUT_TIF" "${OUT_TIF}.tmp" && mv "${OUT_TIF}.tmp" "$OUT_TIF"
fi

echo ""
echo "== Done. Final file: $OUT_TIF =="
gdalinfo "$OUT_TIF" | grep -E "Size is|Pixel Size|Coordinate System"
