
"""Download the original UCI credit card default dataset."""

import hashlib
import logging
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)

SOURCE_FILENAME = "default of credit card clients.xls"
OUTPUT_FILENAME = "credit_card_default.xls"

OUTPUT_PATH = RAW_DATA_DIR / OUTPUT_FILENAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def download_dataset() -> Path:
    """Download and extract the original Excel dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading dataset from UCI")

    response = requests.get(
        DATASET_URL,
        timeout=(10, 120),
    )
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as archive:
        matching_files = [
            name
            for name in archive.namelist()
            if Path(name).name == SOURCE_FILENAME
        ]

        if len(matching_files) != 1:
            raise ValueError(
                "Expected exactly one matching Excel file."
            )

        dataset_bytes = archive.read(matching_files[0])

    if not dataset_bytes.startswith(
        bytes.fromhex("D0CF11E0A1B11AE1")
    ):
        raise ValueError("Downloaded file is not a valid XLS file.")

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")
    temporary_path.write_bytes(dataset_bytes)
    temporary_path.replace(OUTPUT_PATH)

    checksum = hashlib.sha256(dataset_bytes).hexdigest()

    logger.info("Dataset downloaded successfully")
    logger.info("Saved to: %s", OUTPUT_PATH)
    logger.info(
        "File size: %.2f MB",
        OUTPUT_PATH.stat().st_size / 1_000_000,
    )
    logger.info("SHA-256: %s", checksum)

    return OUTPUT_PATH


if __name__ == "__main__":
    download_dataset()
