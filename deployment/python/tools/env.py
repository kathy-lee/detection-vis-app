"""This machine's data locations from the repository's .env, read without importing the
backend. The process environment wins over the file, as in detection_vis_backend/paths.py."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


class _Env(dict):
    def __missing__(self, key):
        raise KeyError(f"{key} is set neither in the environment nor in the repository's .env")


def repo_env(root: Path | None = None) -> dict:
    env = _Env()
    path = Path(root or REPO_ROOT) / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(env) + ["DATASET_ROOTDIR", "MODEL_ROOTDIR", "TMP_ROOTDIR"]:
        if key in os.environ:
            env[key] = os.environ[key]
    return env
