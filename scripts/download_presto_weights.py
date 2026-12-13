"""
Download the pretrained Presto checkpoint (NASA Harvest, MIT licence) used by
services/worldcereal_service/presto_inference.py.

The file is small (~3.2 MB) but *.pt is git-ignored in this repo, so fresh
clones need this step (or `dvc pull` once the file is DVC-tracked).

Usage:
    python scripts/download_presto_weights.py
"""
import hashlib
import os
import sys
import urllib.request

# Pinned to the commit the vendored model code was copied from.
URL = "https://github.com/nasaharvest/presto/raw/11e207a668a34336ced1d8e492a1bd5849b96c4a/data/default_model.pt"
SHA256 = "559c9d76f525bdf2dd3774da8b1e7f1510769b73baacac12e9e4d8d5c67fbe65"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST = os.path.join(PROJECT_ROOT, "models", "presto", "presto_default.pt")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if os.path.exists(DEST) and sha256_of(DEST) == SHA256:
        print(f"Already present and verified: {DEST}")
        return 0
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    tmp = DEST + ".part"
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    digest = sha256_of(tmp)
    if digest != SHA256:
        os.remove(tmp)
        print(f"Checksum mismatch: got {digest}, expected {SHA256}", file=sys.stderr)
        return 1
    os.replace(tmp, DEST)
    print(f"Saved and verified: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
