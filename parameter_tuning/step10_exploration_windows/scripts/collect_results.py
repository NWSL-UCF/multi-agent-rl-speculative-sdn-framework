#!/usr/bin/env python3
"""Copy the result files of a raw run folder into the tracked step folder.

Only the small per-run files are copied (summary.json, lti_metrics.csv, args.json,
environments.json, aggregate_manifest.json). Absolute paths of the machine the runs
were made on are replaced by paths relative to the repository root.

usage: collect_results.py <raw results folder> <tracked destination folder>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
KEEP = {"summary.json", "lti_metrics.csv", "args.json", "environments.json", "aggregate_manifest.json"}


def main() -> None:
    src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    copied = 0
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.name not in KEEP:
            continue
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            out.write_text(path.read_text().replace(str(REPO), "."))
        else:
            shutil.copyfile(path, out)
        copied += 1
    print(f"copied {copied} files to {dst.relative_to(REPO)}")


if __name__ == "__main__":
    main()
