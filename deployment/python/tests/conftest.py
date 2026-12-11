import sys
from pathlib import Path

import pytest

# The equivalence tests run in the repository's .venv, where this folder is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.env import repo_env  # noqa: E402


def _cuda_available():
    try:
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except ImportError:
        return False


def _dataset_available():
    try:
        return Path(repo_env()["DATASET_ROOTDIR"]).is_dir()
    except KeyError:
        return False


def pytest_collection_modifyitems(config, items):
    no_gpu = pytest.mark.skip(reason="ONNX Runtime CUDA provider not available")
    no_data = pytest.mark.skip(reason="DATASET_ROOTDIR not set or missing")
    gpu, data = _cuda_available(), _dataset_available()
    for item in items:
        if "gpu" in item.keywords and not gpu:
            item.add_marker(no_gpu)
        if "dataset" in item.keywords and not data:
            item.add_marker(no_data)
