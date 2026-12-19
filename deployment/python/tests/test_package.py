import ast
import re
import subprocess
import zipfile
from pathlib import Path

import pytest

from radar_detector.errors import BackendError, BundleError, InputError, RadarDetectorError
from tools.env import repo_env

DEPLOY_DIR = Path(__file__).resolve().parents[2]
LIB_DIR = DEPLOY_DIR / "python" / "radar_detector"


def imported_roots(folder):
    roots = set()
    for path in folder.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots.add(node.module.split(".")[0])
    return roots


def test_library_never_imports_training_code():
    assert not ({"torch", "detection_vis_backend", "data"} & imported_roots(LIB_DIR))


def test_no_hard_coded_home_path():
    # dataset and model folders come from .env; a path in someone's home folder works on one PC only
    home_path = re.compile(r"/(home|Users)/\w")
    for path in DEPLOY_DIR.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        assert not home_path.search(path.read_text()), path


def test_repo_env_reads_dotenv_and_environment_wins(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# c\nMODEL_ROOTDIR=/a\nDATASET_ROOTDIR=/b\n")
    # the shell that runs the tests may itself have the variable set
    monkeypatch.delenv("MODEL_ROOTDIR", raising=False)
    monkeypatch.setenv("DATASET_ROOTDIR", "/c")
    env = repo_env(tmp_path)
    assert env["MODEL_ROOTDIR"] == "/a" and env["DATASET_ROOTDIR"] == "/c"


def test_errors_share_a_base():
    assert all(issubclass(e, RadarDetectorError) for e in (BundleError, InputError, BackendError))


def test_engine_error_is_a_radar_detector_error():
    from radar_detector import EngineError, RadarDetectorError
    assert issubclass(EngineError, RadarDetectorError)


def wheel_files(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as z:
        return z.namelist()


@pytest.mark.slow
def test_wheel_holds_only_radar_detector(tmp_path):
    # source archive first, then the wheel from it: a wheel built straight from the folder would
    # also take whatever a stale build/ directory still holds
    subprocess.run(["uv", "build", "--out-dir", str(tmp_path)], cwd=DEPLOY_DIR / "python",
                   check=True, capture_output=True)
    (wheel,) = tmp_path.glob("*.whl")
    files = wheel_files(wheel)
    stray = [f for f in files if not f.startswith("radar_detector/") and ".dist-info/" not in f]
    assert not stray, stray
    assert "radar_detector/bundle_schema.json" in files


@pytest.mark.gpu
def test_tensorrt_and_cuda_bindings_pinned():
    import tensorrt
    from cuda.bindings import runtime
    assert tensorrt.__version__ == "11.5.0.63"
    err, count = runtime.cudaGetDeviceCount()
    assert err == runtime.cudaError_t.cudaSuccess and count >= 1
