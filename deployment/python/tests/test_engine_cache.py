import json

import pytest

from radar_detector.backends import engine_cache

ENVIRONMENT = {"gpu": "NVIDIA GeForce RTX 3090", "compute_capability": "8.6",
               "tensorrt": "11.5.0.63", "cuda_runtime": "13.2"}
SOURCE = "a" * 64


def stored(tmp_path, precision="fp16"):
    record = {**engine_cache.expected_record(precision, SOURCE, ENVIRONMENT),
              "build_date": "2026-12-03T12:00:00", "build_seconds": 3.0}
    engine_cache.store(tmp_path, precision, b"engine bytes", record)
    return record


def test_expected_record_ignores_build_date(tmp_path):
    stored(tmp_path)
    assert engine_cache.load_valid(tmp_path, "fp16",
                                   engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)) == b"engine bytes"


def test_load_valid_none_when_missing(tmp_path):
    assert engine_cache.load_valid(tmp_path, "fp16",
                                   engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)) is None


@pytest.mark.parametrize("key", ["tensorrt", "gpu", "compute_capability", "source_sha256", "precision"])
def test_record_mismatch_invalid(tmp_path, key):
    stored(tmp_path)
    expected = engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)
    assert key in expected
    expected[key] = "something else"
    assert engine_cache.load_valid(tmp_path, "fp16", expected) is None


def test_engine_without_record_invalid(tmp_path):
    stored(tmp_path)
    (tmp_path / "fp16.engine.json").unlink()
    assert engine_cache.load_valid(tmp_path, "fp16",
                                   engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)) is None


@pytest.mark.parametrize("content", ["[]", "null", '"text"'])
def test_record_not_an_object_invalid(tmp_path, content):
    stored(tmp_path)
    (tmp_path / "fp16.engine.json").write_text(content)
    assert engine_cache.load_valid(tmp_path, "fp16",
                                   engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)) is None


def test_damaged_engine_invalid(tmp_path):
    stored(tmp_path)
    (tmp_path / "fp16.engine").write_bytes(b"engine bytes cut sho")
    assert engine_cache.load_valid(tmp_path, "fp16",
                                   engine_cache.expected_record("fp16", SOURCE, ENVIRONMENT)) is None


def test_store_leaves_no_temporary_files(tmp_path):
    record = stored(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fp16.engine", "fp16.engine.json"]
    written = json.loads((tmp_path / "fp16.engine.json").read_text())
    assert {k: v for k, v in written.items() if k != "engine_sha256"} == record
