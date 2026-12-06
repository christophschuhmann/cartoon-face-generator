"""Publish training and evaluation inputs as metadata with portable file paths."""

import io
import json
import tarfile
from common import HERE, ROOT, WORK, PREVIOUS


def main():
    names = [
        "train.jsonl",
        "held.jsonl",
        "new.jsonl",
        "real-words.jsonl",
        "fresh.jsonl",
        "mined-ids.json",
    ]
    names.extend("english-" + s + ".jsonl" for s in ("train", "val", "test"))
    names.extend(s + "-meta.jsonl" for s in ("val", "test", "regression", "fresh"))
    with tarfile.open(HERE / "robby-six-training-manifests.tar.gz", "w:gz") as archive:
        for name in names:
            content = (
                (WORK / name)
                .read_text()
                .replace(str(WORK) + "/", "V3_SCRATCH/")
                .replace(str(ROOT) + "/", "TRAINING_ROOT/")
            )
            # Some legacy inputs use the separate v2 scratch directory in an absolute file path.
            content = content.replace(str(PREVIOUS) + "/", "V2_SCRATCH/")
            for line in content.splitlines():
                row = json.loads(line)
                if isinstance(row, dict) and str(row.get("file", "")).startswith("/"):
                    raise ValueError(
                        f"{name} contains an unmapped absolute source path"
                    )
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    main()
