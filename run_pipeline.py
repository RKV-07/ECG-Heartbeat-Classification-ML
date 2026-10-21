"""Run a contiguous range of pipeline stages on a chosen record subset.

    uv run python run_pipeline.py --from 02 --to 04 --records 100,101 --n-jobs 4
    uv run python run_pipeline.py --from 02b --to 02b          # benchmark only
    uv run python run_pipeline.py --force                      # ignore caches

Stage ids are the s0k numbers: 01, 02, 02b, 03, 04 ... 14.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.common import load_config, log

ROOT = Path(__file__).resolve().parent


def stage_registry() -> dict[str, str]:
    """Stage id -> module name, sorted by id (01, 02, 02b, 03 ... 14)."""
    out: dict[str, str] = {}
    for path in sorted((ROOT / "pipeline").glob("s*.py")):
        stem = path.stem
        out["02b" if stem.startswith("s02b") else stem[1:3]] = stem
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", default="01")
    parser.add_argument("--to", dest="stop", default="14")
    parser.add_argument("--records", default=None,
                        help="comma-separated record ids (default: config)")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="ignore stage caches")
    args = parser.parse_args()

    reg = stage_registry()
    selected = [sid for sid in sorted(reg) if args.start <= sid <= args.stop]
    if not selected:
        parser.error(f"no stage between --from {args.start} and --to {args.stop}; "
                     f"known ids: {sorted(reg)}")

    records = [r.strip() for r in args.records.split(",")] if args.records else None
    cfg = load_config(records=records, n_jobs=args.n_jobs, force=args.force)
    for sid in selected:
        __import__(f"pipeline.{reg[sid]}", fromlist=["run"]).run(cfg)
    log(f"run_pipeline: stages {','.join(selected)} complete")


if __name__ == "__main__":
    main()
