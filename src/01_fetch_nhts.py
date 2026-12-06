# Author: Megh KC
# Copyright (c) 2026 Megh KC
# License: MIT (see LICENSE file in repository root)

"""
01_fetch_nhts.py
Download and extract the 2022 NextGen NHTS V2.1 public CSV archive into data/raw/nhts2022/.

Source:
    Federal Highway Administration (2022). 2022 NextGen National Household Travel Survey Core Data.
    U.S. Department of Transportation, Washington, DC. https://nhts.ornl.gov/downloads
Direct Archive URL (verified from https://nhts.ornl.gov/downloads):
    https://nhts.ornl.gov/media/2022/download/csv.zip
"""

from pathlib import Path
import urllib.request
import zipfile

NHTS_URL = "https://nhts.ornl.gov/media/2022/download/csv.zip"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_NHTS_DIR = REPO_ROOT / "data" / "raw" / "nhts2022"
ZIP_PATH = RAW_NHTS_DIR / "csv.zip"
EXPECTED_CSVS = [
    "hhv2pub.csv",
    "vehv2pub.csv",
    "perv2pub.csv",
    "tripv2pub.csv",
    "ldtv2pub.csv",
]


def fetch_nhts(force: bool = False) -> None:
    RAW_NHTS_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists() or force:
        print(f"Downloading 2022 NextGen NHTS V2.1 CSV archive from {NHTS_URL} ...")
        urllib.request.urlretrieve(NHTS_URL, ZIP_PATH)
        print(f"Saved archive to {ZIP_PATH} ({ZIP_PATH.stat().st_size:,} bytes)")
    else:
        print(f"Archive already exists at {ZIP_PATH}; skipping download.")

    missing = [f for f in EXPECTED_CSVS if not (RAW_NHTS_DIR / f).exists()]
    if missing or force:
        print(f"Extracting {ZIP_PATH} into {RAW_NHTS_DIR} ...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(RAW_NHTS_DIR)
        print("Extraction complete.")
    else:
        print("All expected NHTS CSV files are already present; skipping extraction.")

    for fname in EXPECTED_CSVS:
        fpath = RAW_NHTS_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected file missing after extraction: {fpath}")
        print(f"  OK: {fpath.name} ({fpath.stat().st_size:,} bytes)")


if __name__ == "__main__":
    fetch_nhts()
