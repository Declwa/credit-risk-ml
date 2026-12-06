
"""Freeze and verify dataset partitions before model development."""

import hashlib
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data/processed"

LOCK_PATH = (
    PROJECT_ROOT / "outputs/tables/partition_lock.json"
)

PARTITION_FILES = {
    "source": DATA_DIR / "credit_card_default.csv",
    "development": DATA_DIR / "development.csv",
    "test": DATA_DIR / "test.csv",
    "manifest": DATA_DIR / "split_manifest.csv",
}

RANDOM_STATE = 42


def calculate_sha256(path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def generate_partition_metadata() -> dict:
    """Generate integrity metadata for the frozen partitions."""

    files = {}

    for name, path in PARTITION_FILES.items():

        if not path.is_file():
            raise FileNotFoundError(
                f"Required partition file missing: {path}"
            )

        files[name] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
        }

    manifest = pd.read_csv(
        PARTITION_FILES["manifest"],
        dtype={"profile_group": "uint64"},
    )

    if len(manifest) != 30_000:
        raise ValueError("Unexpected manifest size.")

    if not manifest["customer_id"].is_unique:
        raise ValueError("Duplicate customer IDs in manifest.")

    counts = manifest["partition"].value_counts().to_dict()

    if counts != {
        "development": 24_000,
        "test": 6_000,
    }:
        raise ValueError("Unexpected partition sizes.")

    profile_overlap = (
        manifest.groupby("profile_group")["partition"]
        .nunique()
        .gt(1)
        .sum()
    )

    if profile_overlap != 0:
        raise ValueError("Financial profile leakage detected.")

    return {
        "partition_method": "StratifiedGroupKFold",
        "random_state": RANDOM_STATE,
        "n_splits": 5,
        "total_records": len(manifest),
        "development_records": counts["development"],
        "test_records": counts["test"],
        "financial_profile_overlap": int(profile_overlap),
        "files": files,
    }


def verify_partition_integrity() -> dict:
    """Verify that frozen partition files remain unchanged."""

    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            "Partition lock file has not been created."
        )

    expected = json.loads(
        LOCK_PATH.read_text(encoding="utf-8")
    )

    actual = generate_partition_metadata()

    if actual != expected:
        raise ValueError(
            "Partition integrity check failed. "
            "Dataset files or metadata have changed. "
            "Do not continue model development."
        )

    return actual


def freeze_partitions() -> dict:
    """Create the lock once and verify it on later executions."""

    if LOCK_PATH.exists():
        print("Existing partition lock detected.")
        return verify_partition_integrity()

    metadata = generate_partition_metadata()

    LOCK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOCK_PATH.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)
        file.write("\n")

    print("Partition lock created successfully.")

    return verify_partition_integrity()


def main() -> None:
    """Freeze and verify dataset partition integrity."""

    metadata = freeze_partitions()

    print("\n=== FROZEN DATASET PARTITIONS ===")
    print(f"Total records: {metadata['total_records']:,}")
    print(
        f"Development records: "
        f"{metadata['development_records']:,}"
    )
    print(f"Test records: {metadata['test_records']:,}")
    print(f"Random state: {metadata['random_state']}")
    print(
        f"Financial profile overlap: "
        f"{metadata['financial_profile_overlap']}"
    )

    print("\n=== FILE CHECKSUMS ===")

    for name, details in metadata["files"].items():
        print(f"{name}: {details['sha256']}")

    print("\n=== INTEGRITY SUMMARY ===")
    print(f"Lock file: {LOCK_PATH.relative_to(PROJECT_ROOT)}")
    print("Partition integrity: PASSED")
    print("Dataset partitions: FROZEN")


if __name__ == "__main__":
    main()
