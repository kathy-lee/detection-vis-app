"""TensorRT engines kept on disk, one per precision: <precision>.engine and its record
<precision>.engine.json.

An engine is tied to the model it was built from, the GPU model and the TensorRT and CUDA
versions; the record holds those, and an engine is used only when all of them equal the
current ones. Writing the record last means a crash mid-write leaves an engine without a
record, which counts as missing."""
import hashlib
import json
import os
from pathlib import Path

# kept in the record for people reading it, not compared
INFORMATIONAL = ("build_date", "build_seconds")


def current_environment(device_id: int) -> dict:
    import tensorrt as trt
    from cuda.bindings import runtime as cudart
    err, props = cudart.cudaGetDeviceProperties(device_id)
    if err != cudart.cudaError_t.cudaSuccess:
        from radar_detector.errors import EngineError
        raise EngineError(f"cannot read the properties of GPU {device_id}: {err}")
    err, version = cudart.cudaRuntimeGetVersion()
    name = props.name.decode() if isinstance(props.name, bytes) else str(props.name)
    return {"gpu": name.rstrip("\x00"), "compute_capability": f"{props.major}.{props.minor}",
            "tensorrt": trt.__version__, "cuda_runtime": f"{version // 1000}.{version % 1000 // 10}"}


def expected_record(precision: str, source_sha256: str, environment: dict) -> dict:
    return {"precision": precision, "source_sha256": source_sha256, **environment}


def _paths(cache_dir: Path, precision: str):
    engine = Path(cache_dir) / f"{precision}.engine"
    return engine, engine.with_name(engine.name + ".json")


def load_valid(cache_dir: Path, precision: str, expected: dict) -> bytes | None:
    """The cached engine, or None when it is missing, unreadable, damaged or made for something
    else; None means build it again."""
    engine, record = _paths(cache_dir, precision)
    try:
        stored = json.loads(record.read_text())
        data = engine.read_bytes()
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("engine_sha256") != hashlib.sha256(data).hexdigest():
        return None
    compared = {k: v for k, v in stored.items() if k not in INFORMATIONAL + ("engine_sha256",)}
    return data if compared == expected else None


def discard(cache_dir: Path, precision: str) -> None:
    for path in _paths(cache_dir, precision):
        path.unlink(missing_ok=True)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def store(cache_dir: Path, precision: str, engine: bytes, record: dict) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    engine_path, record_path = _paths(cache_dir, precision)
    record_path.unlink(missing_ok=True)
    _write_atomic(engine_path, bytes(engine))
    # the engine's own checksum, so a damaged or swapped engine file is not taken for this one
    record = {**record, "engine_sha256": hashlib.sha256(bytes(engine)).hexdigest()}
    _write_atomic(record_path, json.dumps(record, indent=2).encode())
