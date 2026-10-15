#!/usr/bin/env bash
set -e

# ============================================================
# EDIT THESE — bbox around your field (Nashik example given)
# ============================================================
MINLON=73.7850
MINLAT=20.0060
MAXLON=73.7960
MAXLAT=20.0160
OUT_3857="/content/sample_field_3857.tif"
OUT_4326="/content/sample_field.tif"
# ============================================================

apt-get install -y -qq gdal-bin > /dev/null 2>&1

echo "== Step 1: Fetching ESRI Wayback latest release number =="
RELEASE=$(python3 -c "
import urllib.request, json
url = 'https://livingatlas.arcgis.com/wayback/wayback-config.json'
data = json.load(urllib.request.urlopen(url, timeout=20))
print(max(int(v['releaseNum']) for v in data.values()))
" 2>/dev/null || echo "")

if [ -z "$RELEASE" ]; then
  echo "Could not fetch release list, falling back to a known recent release number."
  RELEASE=99999   # ESRI wayback endpoint also accepts a generic /1/ path for "current" layer sometimes; adjust if this fails.
fi
echo "Using ESRI Wayback release: $RELEASE"

make_xml () {
  ZOOM=$1
  cat > /tmp/esri.xml <<XMLEOF
<GDAL_WMS>
  <Service name="TMS">
    <ServerUrl>https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/${RELEASE}/\${z}/\${y}/\${x}</ServerUrl>
  </Service>
  <DataWindow>
    <UpperLeftX>-20037508.34</UpperLeftX>
    <UpperLeftY>20037508.34</UpperLeftY>
    <LowerRightX>20037508.34</LowerRightX>
    <LowerRightY>-20037508.34</LowerRightY>
    <TileLevel>${ZOOM}</TileLevel>
    <TileCountX>1</TileCountX>
    <TileCountY>1</TileCountY>
    <YOrigin>top</YOrigin>
  </DataWindow>
  <Projection>EPSG:3857</Projection>
  <BlockSizeX>256</BlockSizeX>
  <BlockSizeY>256</BlockSizeY>
  <BandsCount>3</BandsCount>
  <ZeroBlockHttpCodes>404,400</ZeroBlockHttpCodes>
  <Cache/>
</GDAL_WMS>
XMLEOF
}

try_zoom () {
  ZOOM=$1
  echo "== Trying zoom level $ZOOM (~$(python3 -c "print(round(156543.03392*abs($MAXLAT)/2**$ZOOM if False else 40075016.68/(2**($ZOOM+8)),2))")m/px) =="
  make_xml $ZOOM
  # reproject bbox (EPSG:4326) to EPSG:3857 for -projwin_srs handling directly via gdal_translate's projwin_srs flag
  gdal_translate -q \
    -projwin $MINLON $MAXLAT $MAXLON $MINLAT -projwin_srs EPSG:4326 \
    -a_srs EPSG:3857 \
    /tmp/esri.xml "$OUT_3857" 2>/tmp/esri_${ZOOM}.err

  if [ -s "$OUT_3857" ]; then
    SIZE=$(stat -c%s "$OUT_3857")
    if [ "$SIZE" -gt 20000 ]; then
      echo "SUCCESS at zoom $ZOOM -> $OUT_3857 ($SIZE bytes)"
      return 0
    fi
  fi
  echo "Zoom $ZOOM failed or returned near-empty file. Error log:"
  cat /tmp/esri_${ZOOM}.err 2>/dev/null || true
  return 1
}

echo "== Step 2: Attempting zoom 20 -> 19 -> 18 (highest resolution first) =="
try_zoom 20 || try_zoom 19 || try_zoom 18 || { echo "ALL ZOOM LEVELS FAILED — check network/rate-limit, or try Google/Bing fallback from earlier script."; exit 1; }

echo "== Step 3: Reprojecting to EPSG:4326 (what rasterio/SAM2 pipeline expects) =="
gdalwarp -q -t_srs EPSG:4326 -overwrite "$OUT_3857" "$OUT_4326"

echo "== Done =="
gdalinfo "$OUT_4326" | grep -E "Size is|Pixel Size|Coordinate System"
