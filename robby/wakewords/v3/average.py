"""Average related four-block checkpoints in weight space. All exports still use one encoder."""

import torch
from common import WORK


def main():
    keys = ["d4-s5200", "d4-s6700", "d4-s8200"]
    states = [
        torch.load(WORK / (key + ".pt"), weights_only=True, map_location="cpu")
        for key in keys
    ]
    for key, weights in [("d4-avg2", [0.5, 0.5, 0.0]), ("d4-avg3", [1 / 3] * 3)]:
        result = {}
        for name, value in states[0].items():
            if value.is_floating_point():
                result[name] = sum(s[name] * w for s, w in zip(states, weights) if w)
            else:
                result[name] = value
        torch.save(result, WORK / (key + ".pt"))


if __name__ == "__main__":
    main()
