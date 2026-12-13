"""Shared config, caching and IO helpers for the pipeline stages.

Usage:
    from pipeline.common import load_config, resolve_records, StageIO, log
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.yaml"


def log(msg: str) -> None:
    """ASCII-only console line (Windows console defaults to cp1252)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# config


def load_config(path: Path | None = None, records: Iterable[str] | None = None,
                n_jobs: int | None = None, force: bool = False) -> dict:
    cfg = yaml.safe_load((path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    if records:
        cfg["runtime"]["records"] = [str(r) for r in records]
    if n_jobs is not None:
        cfg["runtime"]["n_jobs"] = n_jobs
    cfg["runtime"]["force"] = bool(force)
    for key in ("mitdb", "artifacts", "outputs"):
        cfg["paths"][key] = str(path_of(cfg, key))
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    return (ROOT / cfg["paths"][key]).resolve()


def aami_map(cfg: dict) -> tuple[dict[str, str], list[str]]:
    """Symbol -> AAMI superclass, plus the class order used everywhere."""
    sym2class = {s: c for c, syms in cfg["aami"].items() for s in syms}
    return sym2class, list(cfg["aami"])


def mitdb_records(cfg: dict) -> list[str]:
    rec_file = path_of(cfg, "mitdb") / "RECORDS"
    if not rec_file.exists():
        raise FileNotFoundError(
            f"{rec_file} not found - clone mitdb/ (read-only) before running the pipeline")
    return [line.strip() for line in rec_file.read_text().splitlines()
            if line.strip() and "/" not in line.strip()]


def resolve_records(cfg: dict) -> list[str]:
    """Records the signal stages operate on: all 48, or the --records smoke subset."""
    available = mitdb_records(cfg)
    chosen = cfg["runtime"].get("records")
    if not chosen:
        return available
    unknown = [r for r in chosen if r not in available]
    if unknown:
        raise ValueError(f"records not in mitdb/RECORDS: {unknown}")
    return chosen


def split_records(cfg: dict) -> tuple[list[str], list[str]]:
    return list(cfg["split"]["ds1"]), list(cfg["split"]["ds2"])


def pacing_records(cfg: dict) -> list[str]:
    return list(cfg["split"]["excluded_paced"])


# hashing + cache


def hash_id(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class StageIO:
    """Cache + atomic writer for one stage.

    A stage writes its artifact, then calls mark(). If the config hash still
    matches on the next run, the stage reports itself fresh and can be skipped.
    """

    def __init__(self, stage: str, cfg: dict, force: bool = False):
        root = path_of(cfg, "artifacts")
        self.stage = stage
        self.cfg = cfg
        self.dir = root / stage
        self.dir.mkdir(parents=True, exist_ok=True)
        self.force = force or cfg["runtime"].get("force", False)
        key_cfg = {k: v for k, v in cfg.items() if k != "runtime"} | {
            "records": cfg["runtime"].get("records")}
        self.key = hash_id({"stage": stage, "cfg": key_cfg})

    def path(self, name: str) -> Path:
        if name == ".." or "/" in name or "\\" in name:
            raise ValueError(f"illegal artifact name: {name}")
        return self.dir / name

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def fresh(self) -> bool:
        if self.force or not self.meta_path.exists():
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return meta.get("key") == self.key

    def mark(self, **extra: Any) -> None:
        _atomic_write_text(self.meta_path, json.dumps(
            {"key": self.key, **extra}, indent=2, default=str))

    def write_parquet(self, df: pd.DataFrame, name: str) -> Path:
        p = self.path(name)
        tmp = p.with_suffix(p.suffix + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
        return p

    def write_json(self, obj: Any, name: str) -> Path:
        p = self.path(name)
        _atomic_write_text(p, json.dumps(obj, indent=2, default=str))
        return p

    def write_text(self, text: str, name: str) -> Path:
        p = self.path(name)
        _atomic_write_text(p, text)
        return p

    def write_report(self, text: str, relpath: str) -> Path:
        """Write a deliverable under outputs/ (reports, figures, models)."""
        p = path_of(self.cfg, "outputs") / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(p, text)
        return p

    def write_npz(self, name: str, **data: Any) -> Path:
        p = self.path(name)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **data)
        tmp.replace(p)
        return p

    def read_parquet(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(name))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# signal helpers


def read_lead(cfg: dict, record: str) -> np.ndarray:
    """Read-only access to one lead of one record.

    MLII is selected by sig_name (record 114 stores it on channel 1); the
    configured lead_channel is only the fallback when the name is missing.
    """
    import wfdb

    mitdb = path_of(cfg, "mitdb")
    rec = wfdb.rdrecord(str(mitdb / record), physical=True)
    names = [str(n) for n in (rec.sig_name or [])]
    channel = names.index("MLII") if "MLII" in names else cfg["lead_channel"]
    sig = rec.p_signal[:, channel]
    if np.isnan(sig).any():
        raise ValueError(f"{record}: NaN samples in signal channel {channel}")
    return np.asarray(sig, dtype=np.float64)


def read_annotations(cfg: dict, record: str) -> tuple[np.ndarray, list[str]]:
    import wfdb

    ann = wfdb.rdann(str(path_of(cfg, "mitdb") / record), "atr")
    return np.asarray(ann.sample), list(ann.symbol)


def samples_between_ms(cfg: dict, ms: float) -> int:
    return max(1, int(round(cfg["fs"] * ms / 1000.0)))


def snap_apex(cfg: dict, sig: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Fiducial refinement: snap detections to the zero-phase-band apex.

    Butterworth-3 bandpass (5-18 Hz) applied zero-phase (filtfilt), then the
    sample of max |x| within +-window_ms of each candidate. This lifts all
    library QRS baselines into the literature-comparable range (raw library
    outputs are not signal-domain argmax); fusion peaks are used raw and are
    NOT passed through this helper.
    """
    from scipy.signal import butter, filtfilt

    fs, refine = cfg["fs"], cfg["refine"]
    b, a = butter(3, [refine["low_hz"], refine["high_hz"]],
                  btype="bandpass", fs=fs)
    x = filtfilt(b, a, sig)
    half = samples_between_ms(cfg, refine["window_ms"])
    out = []
    for p in np.asarray(peaks, dtype=int):
        lo = max(0, int(p) - half)
        hi = min(x.size, int(p) + half + 1)
        out.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.asarray(out, dtype=np.int64)


def parallel(fn: Callable, items: Iterable, n_jobs: int, desc: str = "") -> list:
    from joblib import Parallel, delayed

    items = list(items)
    if desc:
        log(f"{desc}: {len(items)} items")
    if n_jobs == 1 or len(items) <= 1:
        return [fn(x) for x in items]
    out = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(x) for x in items)
    return list(out or [])


def setup_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")


def apply_thresholds(proba, classes, thresholds=None):
    """Convert probabilities to labels using per-class thresholds (or argmax)."""
    proba = np.asarray(proba, dtype=float)
    if thresholds is None:
        return np.asarray(classes)[proba.argmax(axis=1)]
    thr = np.asarray(thresholds, dtype=float)
    return np.asarray(classes)[(proba / thr[None, :]).argmax(axis=1)]


def load_calibrator(cfg: dict, model_name: str):
    """Load per-class isotonic calibrators for a model (None if absent)."""
    import joblib
    p = path_of(cfg, "artifacts") / "s06" / f"isotonic_{model_name}.joblib"
    if not p.exists():
        return None
    return joblib.load(p)


def apply_calibration(proba, classes, cal):
    """Map raw predict_proba through per-class isotonic regressors (identity if cal is None).

    Output rows are renormalized to sum to 1 so downstream per-class
    thresholds (tuned on calibrated probabilities) stay comparable.
    """
    proba = np.asarray(proba, dtype=float)
    if cal is None:
        return proba
    cal_classes = list(cal["classes"])
    out = np.empty_like(proba)
    for i, c in enumerate(classes):
        j = cal_classes.index(c)
        out[:, i] = cal["calibrators"][j].predict(proba[:, i])
    out = np.clip(out, 1e-9, None)
    return out / out.sum(axis=1, keepdims=True)
