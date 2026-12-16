"""Download pinned benchmark files and freeze the Laya-first study inputs.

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
    normalize_row,
    validate_items,
    write_frozen,
)
from jevstudy.schema import write_jsonl


DATASETS: dict[str, dict[str, Any]] = {
    "sciq": {
        "repo": "allenai/sciq",
        "revision": "2c94ad3e1aafab77146f384e23536f97a4849815",
        "calibration_file": "data/validation-00000-of-00001.parquet",
        "calibration_split": "validation",
        "test_file": "data/test-00000-of-00001.parquet",
        "test_split": "test",
        "n_calibration": 300,
        "n_test": 1000,
        "license": "CC-BY-NC-3.0",
        "license_url": "https://creativecommons.org/licenses/by-nc/3.0/",
    },
    "hellaswag": {
        "repo": "Rowan/hellaswag",
        "revision": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "calibration_file": "data/train-00000-of-00001.parquet",
        "calibration_split": "train",
        "test_file": "data/validation-00000-of-00001.parquet",
        "test_split": "validation",
        "n_calibration": 300,
        "n_test": 1000,
        "license": "MIT",
        "license_url": "https://github.com/rowanz/hellaswag/blob/master/LICENSE",
    },
    "medmcqa": {
        "repo": "openlifescienceai/medmcqa",
        "revision": "91c6572c454088bf71b679ad90aa8dffcd0d5868",
        "calibration_file": "data/train-00000-of-00001.parquet",
        "calibration_split": "train",
        "test_file": "data/validation-00000-of-00001.parquet",
        "test_split": "validation",
        "n_calibration": 300,
        "n_test": 1000,
        "license": "Apache-2.0",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
    },
    "strategyqa": {
        "repo": "voidful/StrategyQA",
        "revision": "2279eaf9f2580aef77ed6fa0efd7846c381ab5a0",
        "calibration_file": "strategyqa_train.json",
        "calibration_split": "labeled_train",
        "test_file": "strategyqa_train.json",
        "test_split": "labeled_train",
        "n_calibration": 200,
        "n_test": 500,
        "license": "MIT",
        "license_url": "https://github.com/eladsegal/strategyqa/blob/main/LICENSE",
        "source_url": "https://huggingface.co/datasets/voidful/StrategyQA",
    },
    "mmlu": {
        "repo": "cais/mmlu",
        "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "calibration_file": "all/validation-00000-of-00001.parquet",
        "calibration_split": "validation",
        "test_file": "all/test-00000-of-00001.parquet",
        "test_split": "test",
        "n_calibration": 300,
        "n_test": 1000,
        "license": "MIT",
        "license_url": "https://github.com/hendrycks/test/blob/master/LICENSE",
    },
}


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
    per_dataset: dict[str, list[dict[str, Any]]] = {}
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
        per_dataset[dataset] = items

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
        "study": "laya-first-v1",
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


def write_pilot(items: list[dict[str, Any]], output: Path, *, per_domain: int) -> None:
    selected = []
    for domain in DATASETS:
        domain_rows = [item for item in items if item["domain"] == domain]
        for split, condition, count in (
            ("calibration", "canonical_order", per_domain),
            ("test", "canonical_order", per_domain),
            ("test", "reversed_order", max(1, per_domain // 2)),
        ):
            candidates = [
                row for row in domain_rows
                if row["split"] == split and row["condition_id"] == condition]
            selected.extend(sorted(candidates, key=lambda row: row["item_id"])[:count])
    validate_items(selected)
    write_jsonl(output, selected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/frozen"))
    parser.add_argument("--pilot-out", type=Path, default=Path("data/pilot/items.jsonl"))
    parser.add_argument("--pilot-per-domain", type=int, default=10)
    parser.add_argument("--seed", type=int, default=4901)
    args = parser.parse_args()

    items = prepare_all(args.out, seed=args.seed)
    write_pilot(items, args.pilot_out, per_domain=args.pilot_per_domain)
    print(f"Froze {len(items)} items under {args.out}")
    print(f"Wrote {args.pilot_per_domain} pilot calibration/test rows per domain to {args.pilot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
