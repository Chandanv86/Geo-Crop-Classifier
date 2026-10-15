"""
Create Portable Clean Zip Archive for WorldCereal India Platform
Excludes:
- .venv
- frontend/node_modules
- catboost_info, .cache, .git
- desktop.ini, __pycache__, *.pyc
- models/sam2/karnal_.tif (4.12 GB raw dump; karnal_short.tif is preserved)
- existing *.zip files

Includes:
- All source code (backend, frontend src + dist, services, infra, scripts, docs, tests)
- All 36 Indian states & districts boundary GeoJSON datasets
- All model weights (CatBoost best_model.cbm, SAM 2 hiera large checkpoint, sample tiffs)
- 1-click batch scripts: setup_environment.bat, run_backend.bat, run_frontend.bat
"""
import os
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ZIP = PROJECT_ROOT / "worldcereal-india-platform.zip"

EXCLUDED_DIR_NAMES = {
    ".venv",
    "node_modules",
    ".cache",
    ".git",
    "catboost_info",
    "__pycache__",
}

EXCLUDED_FILES = {
    "desktop.ini",
    "karnal_.tif",  # 4.12 GB raw raster - karnal_short.tif (185 MB) is included
}

STORED_EXTENSIONS = {".pt", ".tif", ".tiff", ".cbm", ".parquet"}


def should_exclude(rel_path: Path) -> bool:
    parts = rel_path.parts
    for p in parts:
        if p in EXCLUDED_DIR_NAMES:
            return True
        if p.startswith(".venv"):
            return True

    name = rel_path.name
    if name in EXCLUDED_FILES:
        return True
    if name.endswith(".pyc") or name.endswith(".pyo"):
        return True
    if name.endswith(".zip") and rel_path.parent == Path("."):
        return True
    return False


def create_archive():
    print(f"Scanning project files in: {PROJECT_ROOT}")
    start_time = time.time()

    files_to_zip = []
    total_uncompressed_bytes = 0

    for root, dirs, files in os.walk(PROJECT_ROOT):
        # Prune excluded directories in-place for efficiency
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIR_NAMES and not d.startswith(".venv")]

        for f in files:
            full_path = Path(root) / f
            rel_path = full_path.relative_to(PROJECT_ROOT)

            if should_exclude(rel_path):
                continue

            try:
                size = full_path.stat().st_size
                files_to_zip.append((full_path, rel_path, size))
                total_uncompressed_bytes += size
            except Exception as e:
                print(f"Skipping {rel_path}: {e}")

    print(f"Found {len(files_to_zip)} files to archive ({total_uncompressed_bytes / (1024*1024):.2f} MB uncompressed).")
    print(f"Writing portable archive to: {OUTPUT_ZIP} ...")

    # Temp file first to ensure atomic write
    temp_zip = PROJECT_ROOT / "worldcereal-india-platform.tmp.zip"
    if temp_zip.exists():
        temp_zip.unlink()

    with zipfile.ZipFile(temp_zip, "w", allowZip64=True) as zf:
        for idx, (full_path, rel_path, size) in enumerate(files_to_zip, 1):
            arcname = str(Path("worldcereal-india-platform") / rel_path).replace("\\", "/")
            ext = full_path.suffix.lower()

            # Fast storage for large binary models/tiffs that are already internally compressed
            compress_type = zipfile.ZIP_STORED if ext in STORED_EXTENSIONS else zipfile.ZIP_DEFLATED

            zf.write(full_path, arcname=arcname, compress_type=compress_type)

            if idx % 100 == 0 or idx == len(files_to_zip):
                pct = (idx / len(files_to_zip)) * 100
                print(f"  [{pct:5.1f}%] Archived {idx}/{len(files_to_zip)}: {rel_path.name}")

    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()
    temp_zip.rename(OUTPUT_ZIP)

    elapsed = time.time() - start_time
    zip_size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 65)
    print(f"SUCCESS! Portable ZIP created: {OUTPUT_ZIP.name}")
    print(f"Final Archive Size: {zip_size_mb:.2f} MB")
    print(f"Total Files Packed: {len(files_to_zip)}")
    print(f"Time Taken:         {elapsed:.1f}s")
    print("=" * 65)


if __name__ == "__main__":
    create_archive()
