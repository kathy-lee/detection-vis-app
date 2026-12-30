"""The Python and the C++ library share <bundle>/engine_cache: an engine built by one must be
taken by the other, or each would rebuild the other's engine on every start.

Needs the C++ build: set RD_CPP_BUILD_DIR to its build folder (deployment/cpp/build)."""
import os
import subprocess
from pathlib import Path

import pytest

from tests.helpers import DATA, tiny_bundle

BUILD_DIR = os.environ.get("RD_CPP_BUILD_DIR")
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not BUILD_DIR, reason="RD_CPP_BUILD_DIR is not set")]


def cpp_build_engine(*arguments) -> subprocess.CompletedProcess:
    program = Path(BUILD_DIR).resolve() / "tools" / "cpp_build_engine"
    return subprocess.run([str(program), *map(str, arguments)], capture_output=True, text=True)


def python_backend(folder, build):
    from radar_detector.backends.tensorrt_backend import TensorRTBackend
    from radar_detector.bundle import load_bundle
    bundle = load_bundle(folder)
    model = bundle.path("model_fp16.onnx")
    return TensorRTBackend(model, bundle.raw["files"][model.name]["sha256"], folder / "engine_cache",
                           "fp16", (1, 16, 8, 8), build=build)


@pytest.fixture
def folder(tmp_path):
    return tiny_bundle(tmp_path, DATA / "tiny_fp32.onnx", DATA / "tiny_fp16.onnx")


def test_cpp_accepts_an_engine_built_by_python(folder):
    assert cpp_build_engine(folder, "--precisions", "fp16", "--check").returncode != 0
    backend = python_backend(folder, build=True)
    assert backend.options["engine"] == "built"
    backend.close()
    checked = cpp_build_engine(folder, "--precisions", "fp16", "--check")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    # and the C++ tool leaves it alone instead of building over it
    before = (folder / "engine_cache" / "fp16.engine.json").read_text()
    reused = cpp_build_engine(folder, "--precisions", "fp16")
    assert reused.returncode == 0 and "fp16: cached" in reused.stdout, reused.stdout + reused.stderr
    assert (folder / "engine_cache" / "fp16.engine.json").read_text() == before


def test_python_accepts_an_engine_built_by_cpp(folder):
    built = cpp_build_engine(folder, "--precisions", "fp16")
    assert built.returncode == 0 and "fp16: built" in built.stdout, built.stdout + built.stderr
    before = (folder / "engine_cache" / "fp16.engine.json").read_text()
    backend = python_backend(folder, build=False)
    assert backend.options["engine"] == "cached"
    backend.close()
    assert (folder / "engine_cache" / "fp16.engine.json").read_text() == before
