"""Run every pipeline stage in order, one log line each.

Pass 1 = stages 01-04 (02b is the detector benchmark); 05-14 are stubs that
keep the order honest.

    uv run python main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.common import load_config, log

ROOT = Path(__file__).resolve().parent


def stage_ids() -> list[str]:
    """Ordered stage ids (01..14, with 02b between 02 and 03)."""
    out = set()
    for path in (ROOT / "pipeline").glob("s*.py"):
        stem = path.stem
        out.add("02b" if stem.startswith("s02b") else stem[1:3])
    return sorted(out)


def stage_module(stage_id: str) -> str:
    pkg = ROOT / "pipeline"
    for path in pkg.glob(f"s{stage_id}_*.py"):
        return path.stem
    raise KeyError(f"no pipeline module for stage {stage_id}")


def main() -> None:
    cfg = load_config()
    for stage in stage_ids():
        __import__(f"pipeline.{stage_module(stage)}", fromlist=["run"]).run(cfg)
    log(f"main: pipeline complete ({len(stage_ids())} stages)")


if __name__ == "__main__":
    main()
