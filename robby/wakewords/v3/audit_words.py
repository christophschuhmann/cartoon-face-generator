"""Optional independent transcription audit on all six held-out positive phrases."""

import base64
import json
import re
import time
import httpx
import numpy as np
from common import HERE, WORK, GROUPS, WORDS
from features import manifest, read

ALIASES = {
    "robbi": "robby",
    "robbie": "robby",
    "robi": "robby",
    "roby": "robby",
    "he": "hey",
    "hej": "hey",
    "heh": "hey",
    "hei": "hey",
    "hi": "hey",
    "stopp": "stop",
}


def main():
    rows = [
        r
        for r in manifest(WORK / "held.jsonl")
        if r["split"] == "test" and r["group"] in GROUPS
    ]
    out = []
    with httpx.Client(
        base_url="http://127.0.0.1:8822", trust_env=False, timeout=45
    ) as c:
        for i in range(0, len(rows), 8):
            part = rows[i : i + 8]
            data = [
                base64.b64encode(
                    np.pad(read(r), (3200, 4800)).astype("<f4").tobytes()
                ).decode()
                for r in part
            ]
            for attempt in range(4):
                res = c.post("/batch/parakeet_redux", json={"audio": data})
                if res.status_code != 429 or attempt == 3:
                    break
                time.sleep(1)
            res.raise_for_status()
            for r, z in zip(part, res.json()["results"], strict=True):
                words = [
                    ALIASES.get(w, w) for w in re.findall(r"\w+", z["text"].casefold())
                ]
                want = WORDS[GROUPS.index(r["group"])].split("_")
                out.append(
                    {
                        "id": r["id"],
                        "group": r["group"],
                        "asr": z["text"],
                        "confirmed": words[-2:] == want,
                        "revision": z.get("revision"),
                    }
                )
    (HERE / "asr-audit.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    )


if __name__ == "__main__":
    main()
