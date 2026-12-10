"""Download the Azure Predictive Maintenance dataset from Kaggle into data/raw/.

Credentials are read from a `.env` file at the project root
(KAGGLE_USERNAME and KAGGLE_KEY). See `.env.example`.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# The Kaggle client authenticates when it is imported, so the environment
# must be populated first.
load_dotenv(ROOT / ".env")

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

from pdm.config import KAGGLE_DATASET, RAW_DIR, RAW_FILES  # noqa: E402


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in RAW_FILES.values() if not (RAW_DIR / f).exists()]
    if not missing:
        print(f"All raw files already present in {RAW_DIR}")
        return

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {KAGGLE_DATASET} ...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(RAW_DIR), unzip=True, quiet=False)

    still_missing = [f for f in RAW_FILES.values() if not (RAW_DIR / f).exists()]
    if still_missing:
        raise FileNotFoundError(f"Download finished but files are missing: {still_missing}")
    print(f"Saved {len(RAW_FILES)} files to {RAW_DIR}")


if __name__ == "__main__":
    main()
