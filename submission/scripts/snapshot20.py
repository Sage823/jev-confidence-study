import json, hashlib, gzip, re
from pathlib import Path
from jevstudy.schema import read_jsonl
from jevstudy.adapters.qwen_local import parse_final_choice

p = Path("data/large/items.jsonl")
items = read_jsonl(p)
out = Path("experiments/large/final")
out.mkdir(parents=True, exist_ok=True)
for model in ("q8", "q32"):
    root = Path("runs/large") / model
    cfg = json.loads((root / "worker0.json").read_text())
    assert cfg["input_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    for w in root.glob("worker*.json"):
        assert json.loads(w.read_text()) == cfg
    fixed = {
        r["item_id"]: r
        for r in read_jsonl("runs/" + model + "-full/predictions.jsonl")
        if r["condition_id"] == "canonical_order"
    }
    result = {}
    for file in root.glob("????-??.json"):
        i, j = map(int, file.stem.split("-"))
        r = json.loads(file.read_text())
        x = items[i]
        assert (
            0 <= j < 20
            and r["item_id"] == x["item_id"]
            and r["index"] == j
            and r["condition_id"] == x["condition_id"]
        )
        assert (
            r["fixed"] == fixed[x["item_id"]]["answer_key"]
            and r["model"] == model
            and r["revision"] == cfg["revision"]
        )
        assert (
            r["seed"]
            == int(
                hashlib.sha256(("4901:" + x["item_id"]).encode()).hexdigest()[:8], 16
            )
            + j
        )
        plain = re.sub(
            r"(\bFINAL\s*:\s*)\*\*([A-Z])\*\*", r"\1\2", r["raw"], flags=re.I
        )
        assert r["strict"] == parse_final_choice(r["raw"], x["option_order"])
        assert r["normalized"] == (
            r["strict"] or parse_final_choice(plain, x["option_order"])
        )
        result[i, j] = [
            r["strict"],
            r["normalized"],
            r["tokens"],
            int(r["finish"] == "length"),
        ]
    print(model, len(result), flush=True)
    rows = [[result.get((i, j)) for j in range(20)] for i in range(len(items))]
    tmp = out / (model + "-scores.tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(dict(config=cfg, rows=rows), f)
    tmp.replace(out / (model + "-scores.gz"))
