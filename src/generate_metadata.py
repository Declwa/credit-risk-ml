
"""Generate reproducible dataset provenance and metadata."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.validate_data import audit_dataset, validate_dataset
from src.prepare_data import prepare_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = (
    PROJECT_ROOT / "data/raw/credit_card_default.xls"
)

PROCESSED_PATH = (
    PROJECT_ROOT / "data/processed/credit_card_default.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs/tables/dataset_metadata.json"
)


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def file_metadata(path: Path) -> dict:
    """Return file provenance information."""

    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def generate_metadata() -> dict:
    """Validate datasets and generate analytical metadata."""

    raw = pd.read_excel(
        RAW_PATH,
        header=1,
        engine="calamine",
    )

    validate_dataset(raw)

    processed = pd.read_csv(PROCESSED_PATH)

    expected_processed = prepare_dataset(raw)

    pd.testing.assert_frame_equal(
        expected_processed,
        processed,
    )

    target = processed["default_next_month"]

    metadata = {
        "dataset": {
            "title": "Default of Credit Card Clients",
            "creator": "I-Cheng Yeh",
            "repository": "UCI Machine Learning Repository",
            "citation_year": 2009,
            "dataset_id": 350,
            "doi": "10.24432/C55S3H",
            "source_url": "https://doi.org/10.24432/C55S3H",
            "license": "CC BY 4.0",
            "geography": "Taiwan",
            "currency": "NTD",
            "observation_start": "2005-04",
            "observation_end": "2005-09",
        },
        "files": {
            "raw": file_metadata(RAW_PATH),
            "processed": file_metadata(PROCESSED_PATH),
        },
        "dataset_statistics": {
            "raw_records": len(raw),
            "processed_records": len(processed),
            "columns": processed.shape[1],
            "potential_predictors": processed.shape[1] - 2,
            "records_removed": len(raw) - len(processed),
            "missing_values": int(
                processed.isna().sum().sum()
            ),
            "unique_customer_ids": int(
                processed["customer_id"].nunique()
            ),
            "duplicate_customer_ids": int(
                processed["customer_id"].duplicated().sum()
            ),
            "non_default_customers": int(target.eq(0).sum()),
            "default_customers": int(target.eq(1).sum()),
            "default_rate": round(float(target.mean()), 6),
            "default_rate_percent": round(
                float(target.mean() * 100), 2
            ),
        },
        "raw_data_quality_audit": audit_dataset(raw),
        "validation": {
            "raw_validation": "passed",
            "processed_integrity": "passed",
            "target_preservation": "passed",
        },
        "columns": [
            {
                "name": column,
                "dtype": str(processed[column].dtype),
                "missing_values": int(
                    processed[column].isna().sum()
                ),
                "unique_values": int(
                    processed[column].nunique()
                ),
            }
            for column in processed.columns
        ],
    }

    return metadata


def main() -> None:
    """Generate and export dataset metadata."""

    metadata = generate_metadata()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(metadata, indent=4) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(OUTPUT_PATH)

    print("\n=== DATASET METADATA SUMMARY ===")

    for name, value in metadata["dataset_statistics"].items():
        print(f"{name}: {value}")

    print("\n=== FILE CHECKSUMS ===")
    print(f"Raw SHA-256: {metadata['files']['raw']['sha256']}")
    print(
        f"Processed SHA-256: "
        f"{metadata['files']['processed']['sha256']}"
    )

    print("\n=== EXPORT SUMMARY ===")
    print(f"Output: {OUTPUT_PATH}")
    print("Metadata generation: PASSED")


if __name__ == "__main__":
    main()
