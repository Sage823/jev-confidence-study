"""Download pinned benchmark files and freeze inputs for the five benchmarks.

Raw files stay in the Hugging Face cache and normalized records stay under the
Git-ignored data/ directory. No benchmark content is written by this script as
version-controlled source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table

from jevstudy.prepare import (
    combine_frozen,
    freeze_dataset,
    write_frozen,
)

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/study.json").read_text())
DATASETS = CONFIG["datasets"]


def _download(spec: dict[str, Any], filename: str) -> Path:
    return Path(hf_hub_download(
        spec["repo"],
        filename,
        repo_type="dataset",
        revision=spec["revision"],
        token=False,
    ))


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        return read_table(path).to_pylist()
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{path}: expected a JSON list of objects")
    return value


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_all(output_root: Path, *, seed: int) -> list[dict[str, Any]]:
    for dataset, spec in DATASETS.items():
        calibration_file = _download(spec, spec["calibration_file"])
        if spec["test_file"] == spec["calibration_file"]:
            test_file = calibration_file
        else:
            test_file = _download(spec, spec["test_file"])
        calibration_rows = _read_rows(calibration_file)
        test_rows = calibration_rows if test_file == calibration_file else _read_rows(test_file)
        items = freeze_dataset(
            dataset,
            calibration_rows,
            test_rows,
            calibration_source_split=spec["calibration_split"],
            test_source_split=spec["test_split"],
            revision=spec["revision"],
            n_calibration=spec["n_calibration"],
            n_test=spec["n_test"],
            seed=seed,
            order_items=200,
            source_url=spec.get("source_url"),
        )
        manifest = {
            "dataset": dataset,
            "repository": spec["repo"],
            "revision": spec["revision"],
            "source_license": spec["license"],
            "source_license_url": spec["license_url"],
            "seed": seed,
            "n_calibration": spec["n_calibration"],
            "n_test": spec["n_test"],
            "order_items": 200,
            "calibration_source_split": spec["calibration_split"],
            "test_source_split": spec["test_split"],
            "source_files": [
                {"path": str(calibration_file), "sha256": _digest(calibration_file)},
                *(
                    []
                    if test_file == calibration_file
                    else [{"path": str(test_file), "sha256": _digest(test_file)}]
                ),
            ],
        }
        write_frozen(output_root / dataset, items, manifest)

    combined = combine_frozen(
        [output_root / dataset / "items.jsonl" for dataset in DATASETS])
    calibration_count = sum(
        item["split"] == "calibration" for item in combined)
    test_count = sum(
        item["split"] == "test" and item["condition_id"] == "canonical_order"
        for item in combined)
    reversed_count = sum(
        item["split"] == "test" and item["condition_id"] == "reversed_order"
        for item in combined)
    if (calibration_count, test_count, reversed_count) != (1400, 4500, 1000):
        raise ValueError(
            f"protocol count mismatch: calibration={calibration_count}, "
            f"test={test_count}, reversed={reversed_count}")
    write_frozen(output_root / "all", combined, {
        "study": "jev-confidence-v4",
        "seed": seed,
        "datasets": list(DATASETS),
        "expected_counts": {
            "calibration": calibration_count,
            "canonical_test": test_count,
            "reversed_test": reversed_count,
            "total": len(combined),
        },
        "source_manifests": [
            str(output_root / dataset / "manifest.json") for dataset in DATASETS],
    })
    return combined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/frozen"))
    parser.add_argument("--seed", type=int, default=4901)
    args = parser.parse_args()

    items = prepare_all(args.out, seed=args.seed)
    print(f"Froze {len(items)} items under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
