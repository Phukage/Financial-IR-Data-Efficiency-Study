from __future__ import annotations

import json
import logging
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def configure_logging(log_path: str | Path = "run.log") -> None:
    """Configure consistent console and file logging."""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(target)], force=True)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for_torch() -> torch.device:
    """Return the best available PyTorch device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.getLogger(__name__).info("Using device: %s", device)
    return device


def save_pickle(obj: Any, path: str | Path) -> None:
    """Save an object using the project's pickle protocol."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(obj, handle, protocol=4)


def load_pickle(path: str | Path, command: str) -> Any:
    """Load a pickle file or raise an actionable missing-file error."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Required file not found at {target.resolve()}.\nRun: {command}")
    with target.open("rb") as handle:
        return pickle.load(handle)


def write_json(obj: Any, path: str | Path) -> None:
    """Write JSON data with stable, readable formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, indent=2), encoding="utf-8")
