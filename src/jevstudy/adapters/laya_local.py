"""Local Laya adapter for a pinned System One English checkpoint.

The optional Laya runtime is imported only when a real local run is requested.
All response normalization and provenance work remains dependency-free for tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Protocol

from ..signals import extract_signals


DEFAULT_MODEL_ID = "convaiinnovations/laya"


class LayaEngine(Protocol):
    model_id: str
    revision: str

    def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]: ...


class LocalLayaEngine:
    """Load the classic English encoder through a pinned, unauthenticated download."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, *, revision: str,
                 device: str = "cpu"):
        if model_id != DEFAULT_MODEL_ID:
            raise ValueError(f"model_id must be {DEFAULT_MODEL_ID}")
        if not revision or revision.lower() in {"main", "latest"}:
            raise ValueError("pin a Hugging Face commit revision")
        try:
            import laya

            self.laya = laya
        except ImportError as exc:
            raise RuntimeError(
                "install the optional Laya dependencies: python -m pip install -e '.[laya]'"
            ) from exc

        # A stale optional HF login must not turn a public-weight download into a 401.
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.agent = laya.Agent(
                model_id, revision=revision, device=device, token=False, vegaml=False)
        self.load_warnings = [str(item.message) for item in caught]
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.runtime_versions = _runtime_versions()
        self.checkpoint_config = getattr(self.agent, "cfg", None)

    def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        return self.agent.predict(state, questions)


def _runtime_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    result = {}
    for package in ("laya", "torch", "transformers"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not installed"
    return result


def build_choice_request(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Convert one normalized multiple-choice item to Laya's typed request."""
    required = ("item_id", "domain", "split", "question", "options", "gold_key")
    missing = [field for field in required if field not in item]
    if missing:
        raise ValueError(f"item is missing fields: {missing}")
    if item["split"] not in {"calibration", "test"}:
        raise ValueError("item split must be calibration or test")
    options = item["options"]
    if not isinstance(options, dict) or len(options) < 2:
        raise ValueError("options must map at least two keys to option text")
    if item["gold_key"] not in options:
        raise ValueError("gold_key must be one of the option keys")
    option_order = item.get("option_order", list(options))
    if set(option_order) != set(options) or len(option_order) != len(options):
        raise ValueError("option_order must contain each option key exactly once")

    questions = {
        "answer": {
            "type": "choice",
            "instructions": "Choose the option that correctly answers the question in the state.",
            "criteria": {str(key): str(options[key]) for key in option_order},
        }
    }
    return str(item["question"]), questions


def prediction_from_response(item: dict[str, Any], state: str,
                             questions: dict[str, Any], response: dict[str, Any],
                             latency_ms: float, run_id: str, *,
                             engine: LayaEngine) -> dict[str, Any]:
    """Normalize one Laya choice response and retain its raw provenance."""
    try:
        answer = response["answers"]["answer"]
        answer_key = str(answer["choice"])
        raw_probs = answer["probabilities"]
        usage = response.get("usage") or {}
    except (KeyError, TypeError) as exc:
        raise ValueError("response is missing answers.answer.choice/probabilities") from exc

    options = item["options"]
    if answer_key not in options:
        raise ValueError(f"Laya returned unknown choice key: {answer_key}")
    if not isinstance(raw_probs, dict) or set(raw_probs) != set(options):
        raise ValueError("Laya probability keys do not match the requested option keys")
    raw = {str(key): float(value) for key, value in raw_probs.items()}
    if any(not math.isfinite(value) or value < 0 for value in raw.values()):
        raise ValueError("Laya probabilities must be finite and nonnegative")
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Laya returned a probability distribution with zero total")
    normalized = {key: value / total for key, value in raw.items()}

    protocol = {
        "model_id": engine.model_id,
        "revision": engine.revision,
        "state": state,
        "questions": questions,
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    record = {
        "run_id": run_id,
        "source_kind": "model_output",
        "source": item.get("source", {}),
        "protocol_hash": protocol_hash,
        "item_id": str(item["item_id"]),
        "domain": str(item["domain"]),
        "split": str(item["split"]),
        "question": str(item["question"]),
        "options": options,
        "gold_key": str(item["gold_key"]),
        "model_id": f"laya:{engine.model_id}",
        "condition_id": str(item.get("condition_id", "canonical_order")),
        "answer_key": answer_key,
        "option_order": list(item.get("option_order", list(options))),
        "raw_option_probabilities": raw,
        "option_probabilities": normalized,
        "model_revision": engine.revision,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round(latency_ms, 3),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "state_tokens": usage.get("state_tokens"),
        "state_tokens_dropped": usage.get("state_tokens_dropped"),
        "truncated": bool(usage.get("truncated", False)),
        "raw_response": response,
    }
    record["signals"] = extract_signals(record)
    record["correct"] = int(answer_key == record["gold_key"])
    return record


def run_one_laya(item: dict[str, Any], engine: LayaEngine, run_id: str) -> dict[str, Any]:
    state, questions = build_choice_request(item)
    start = time.perf_counter()
    response = engine.predict(state, questions)
    latency_ms = (time.perf_counter() - start) * 1000
    return prediction_from_response(
        item, state, questions, response, latency_ms, run_id, engine=engine)
