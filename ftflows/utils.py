"""Results directories and file I/O."""

import json
import os
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(os.environ.get("FTFLOWS_RESULTS", Path(__file__).resolve().parents[1] / "results"))


def run_dir(tag):
    """results/<tag>/: config.json, train.json, state.npz (with parameter snapshots), eval.json, preopt.json, plots/."""
    d = RESULTS_DIR / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic(path, write, mode):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, mode) as f:
        write(f)
    tmp.replace(path)


def save_json(path, obj):
    _atomic(Path(path), lambda f: json.dump(obj, f, indent=1), "w")


def save_npz(path, arrays):
    _atomic(Path(path), lambda f: np.savez(f, **arrays), "wb")


def load_json(path):
    with open(path) as f:
        return json.load(f)
