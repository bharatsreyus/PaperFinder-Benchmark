"""Shared helpers for the command-line scripts."""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rel(path) -> Path:
    """Resolve a config path relative to the repository root."""
    return REPO_ROOT / path
