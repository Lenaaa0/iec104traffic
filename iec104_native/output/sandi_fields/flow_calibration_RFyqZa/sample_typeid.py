"""Sample an offline count histogram for one scenario at a supplied field count."""
import argparse
import json
from pathlib import Path

import numpy as np
from flow_type import SCENES, sample_histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("length", type=int)
    parser.add_argument("--seed", type=int, default=927)
    args = parser.parse_args()
    if args.length <= 0:
        parser.error("length must be positive")
    folder = Path(__file__).resolve().parent
    info = json.loads((folder/"field_mixture.json").read_text())
    with np.load(folder/"typeid.npz") as data:
        table = data[args.scene+"_typeid"]
    hist = sample_histogram(table, info["selected_gates"][args.scene], args.length,
                            np.random.default_rng(args.seed))
    print(json.dumps({str(i): int(n) for i,n in enumerate(hist) if n}))


if __name__ == "__main__":
    main()
