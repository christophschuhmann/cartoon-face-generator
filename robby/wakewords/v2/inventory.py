"""Fingerprint all new takes and exclude exact duplicate recordings from training."""

from collections import Counter
import hashlib, json
from generate import HERE, WORK, ROOT
from data import originals
from features import manifest


def fingerprint(r):
    return hashlib.sha256((ROOT / r["file"]).read_bytes()).digest()


def training_set():
    new = manifest(WORK / "new.jsonl")
    old = originals("train")
    exclude = {fingerprint(r) for r in new if r["split"] != "train"}
    seen = set()
    rows = []
    counts = Counter()
    skips = Counter()
    groups = Counter()
    for source, rr in [
        ("prior", old),
        ("new", [r for r in new if r["split"] == "train"]),
    ]:
        for r in rr:
            h = fingerprint(r)
            if h in exclude or h in seen:
                skips[source] += 1
                continue
            seen.add(h)
            rows.append(r)
            counts[source] += 1
            groups[r["group"]] += 1
    return rows, dict(
        old_takes=len(old),
        new_takes=sum(r["split"] == "train" for r in new),
        new_by_split=dict(Counter(r["split"] for r in new)),
        unique_admitted=dict(counts),
        removed=dict(skips),
        train_groups=dict(groups),
        all_unique_training_files=len(rows),
    )


if __name__ == "__main__":
    rr, stats = training_set()
    print(json.dumps(stats, indent=2))
    (HERE / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n")
