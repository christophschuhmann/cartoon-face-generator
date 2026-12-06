"""New human-speech distractors, excluding every previously used recording and transcript."""

import csv, io, json, tarfile
from pathlib import Path
from urllib.request import urlopen
from generate import WORK, ROOT
from features import manifest
from backgrounds import FLEURS, save, urlbytes


def main():
    old = [
        r
        for p in [
            *(ROOT / "corpus/background").glob("*.jsonl"),
            ROOT / "corpus/freshbg.jsonl",
        ]
        for r in manifest(p)
    ]
    seen = {r["id"] for r in old}
    texts = {r.get("phrase", "").casefold() for r in old}
    rows = []
    for split in ["test", "dev", "train"]:
        labels = {
            r[1]: r[2]
            for r in csv.reader(
                io.StringIO(urlbytes(FLEURS + split + ".tsv").decode()), delimiter="\t"
            )
            if len(r) >= 3
        }
        with (
            urlopen(FLEURS + "audio/" + split + ".tar.gz", timeout=120) as raw,
            tarfile.open(fileobj=raw, mode="r|gz") as archive,
        ):
            for m in archive:
                name = Path(m.name).name
                rid = "fleurs-" + name[:-4]
                phrase = labels.get(name, "")
                if (
                    not m.isfile()
                    or not phrase
                    or rid in seen
                    or phrase.casefold() in texts
                ):
                    continue
                if any(
                    w in phrase.casefold()
                    for w in ["robby", "robbie", "robbi", "los bitte", "los, bitte"]
                ):
                    continue
                rows.append(
                    save(
                        dict(
                            id=rid,
                            file=str(WORK / "holdout-bg" / (rid + ".flac")),
                            engine="fleurs",
                            split="test",
                            phrase=phrase,
                            group="ordinary",
                            source_split=split,
                        ),
                        archive.extractfile(m).read(),
                    )
                )
                texts.add(phrase.casefold())
                seen.add(rid)
                if len(rows) >= 320:
                    break
        if len(rows) >= 320:
            break
    (WORK / "new-bg.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print(len(rows), sum(r["duration"] for r in rows) / 3600, flush=True)


if __name__ == "__main__":
    main()
