from pathlib import Path
import re, json, gzip
from collections import Counter
from jevstudy.schema import read_jsonl

items = read_jsonl("data/large/items.jsonl")
root = Path("experiments/large/final")
dest = root / "alternate"
dest.mkdir(exist_ok=True)


def clean(t):
    return " ".join(t.strip().rstrip(".").casefold().split())


def recover(raw, options):
    if "</think>" not in raw:
        return
    t = raw.rsplit("</think>", 1)[1].replace("<|im_end|>", "").strip()
    if len(re.findall(r"\bFINAL\b", t, flags=re.I)) != 1:
        return
    line = t.splitlines()[-1].replace("**", "").strip()
    line = re.sub(r"\\boxed\{([A-D])\}", r"\1", line)
    match = re.fullmatch(r"FINAL\s*:\s*\$?([A-D])\$?\s*(?:[.)]\s*(.*))?", line, re.I)
    if not match:
        return
    key = match.group(1).upper()
    if key not in options:
        return
    suffix = match.group(2) or ""
    if suffix and clean(suffix) != clean(options[key]):
        return
    return key


for name in ["q8", "q32"]:
    a = json.load(gzip.open(root / (name + "-scores.gz")))
    changes = Counter()
    for i, row in enumerate(a["rows"]):
        for j, b in enumerate(row):
            if not b or b[1] != None or b[3]:
                continue
            r = json.load(open(f"runs/large/{name}/{i:04}-{j:02}.json"))
            assert (
                r["item_id"] == items[i]["item_id"]
                and r["index"] == j
                and r["normalized"] == None
            )
            v = recover(r["raw"], items[i]["options"])
            if v:
                b[1] = v
                if j < 20 and items[i]["split"] == "test":
                    changes[items[i]["domain"]] += 1
    a["config"]["parse_variant"] = "posthoc-final-line-v1"
    with gzip.open(dest / (name + "-scores.gz"), "wt") as f:
        json.dump(a, f)
    print(name, changes)
