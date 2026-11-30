import ast
from pathlib import Path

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


def test_no_hard_coded_dataset_path():
    forbidden = "/home/kangle/" + "dataset"
    for path in DEPLOY_DIR.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        assert forbidden not in path.read_text(), path


def test_repo_env_reads_dotenv_and_environment_wins(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# c\nMODEL_ROOTDIR=/a\nDATASET_ROOTDIR=/b\n")
    monkeypatch.setenv("DATASET_ROOTDIR", "/c")
    env = repo_env(tmp_path)
    assert env["MODEL_ROOTDIR"] == "/a" and env["DATASET_ROOTDIR"] == "/c"


def test_errors_share_a_base():
    assert all(issubclass(e, RadarDetectorError) for e in (BundleError, InputError, BackendError))
