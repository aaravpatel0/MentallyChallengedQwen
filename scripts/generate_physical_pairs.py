from __future__ import annotations

import argparse
from pathlib import Path

from cognitive_weight_lab.physical_pairs import write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulator-verified navigation pairs")
    parser.add_argument("--output", type=Path, default=Path("data/physical_pairs_v2"))
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--dev", type=int, default=200)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(args.train, args.dev, args.test) <= 0:
        parser.error("split counts must be positive")
    manifest = write_splits(args.output, {"train": args.train,
                                           "dev": args.dev, "test": args.test}, args.seed)
    print(f"Wrote {manifest['splits']} to {args.output}")


if __name__ == "__main__":
    main()
