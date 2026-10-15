"""Download geoBoundaries ADM3 simplified GeoJSON for India."""
import urllib.request
import os

URL = "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/IND/ADM3/geoBoundaries-IND-ADM3_simplified.geojson"
DEST = ".cache/geoboundaries_adm3_simplified.geojson"

os.makedirs(os.path.dirname(DEST), exist_ok=True)
print(f"Downloading from {URL} ...")
urllib.request.urlretrieve(URL, DEST)
size_mb = os.path.getsize(DEST) / 1024 / 1024
print(f"Downloaded: {size_mb:.1f} MB -> {DEST}")
