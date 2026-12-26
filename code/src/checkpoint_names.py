"""Resolve checkpoint names across AtmosBench releases without loading PyTorch."""
from pathlib import Path

DEFAULT_MODEL_ID = "physicalsdc_run1"
_LEGACY_PREFIX = "adair_"
_MATCHED_RUNS = ("physicalsdc_run", "rawlog_run", "clip_run", "null_run", "asinh_run")


def canonical_model_id(name: str) -> str:
    short = name.removeprefix(_LEGACY_PREFIX)
    return short if short.startswith(_MATCHED_RUNS) else name


def checkpoint_path(directory: Path, filename: str) -> Path:
    path = directory / filename
    if not path.exists() and filename.startswith(_MATCHED_RUNS):
        legacy = directory / (_LEGACY_PREFIX + filename)
        if legacy.is_file():
            return legacy
    return path
