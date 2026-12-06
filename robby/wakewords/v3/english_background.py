"""Extract a bounded published FLEURS en_us subset from each official split."""

import csv
import io
import json
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from common import WORK
from backgrounds import FLEURS, save, urlbytes


def fetch(spec):
    remote, split, limit = spec
    dst = WORK / f"english-{split}.jsonl"
    if dst.exists():
        return
    base = FLEURS.replace("/de_de/", "/en_us/")
    transcripts = {
        r[1]: r[2]
        for r in csv.reader(
            io.StringIO(urlbytes(base + remote + ".tsv").decode()), delimiter="\t"
        )
        if len(r) > 2
    }
    rows = []
    with (
        urlopen(base + "audio/" + remote + ".tar.gz", timeout=90) as raw,
        tarfile.open(fileobj=raw, mode="r|gz") as archive,
    ):
        for member in archive:
            name = Path(member.name).name
            phrase = transcripts.get(name, "")
            if (
                not member.isfile()
                or not phrase
                or re.search(
                    r"\b(robby|robbie|robbi|(stop|go)\W+please)\b", phrase, re.I
                )
            ):
                continue
            uid = "en-fleurs-" + name[:-4]
            rows.append(
                save(
                    dict(
                        id=uid,
                        engine="fleurs",
                        lang="en",
                        category="English read speech",
                        group="ordinary",
                        split=split,
                        phrase=phrase,
                        file=str(WORK / "background" / split / (uid + ".flac")),
                    ),
                    archive.extractfile(member).read(),
                )
            )
            if len(rows) == limit:
                break
    assert len(rows) == limit
    dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(split, len(rows), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                fetch,
                [("train", "train", 420), ("dev", "val", 150), ("test", "test", 350)],
            )
        )
