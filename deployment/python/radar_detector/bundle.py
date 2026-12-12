"""Load and check a model bundle: bundle.json plus the files it lists.

Order matters: the format version is read before anything else is interpreted, then the
schema, then the checksum of every listed file, so a bundle from another library version or
with changed files is refused before it can run."""
import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import jsonschema

from radar_detector.errors import BundleError
from radar_detector.temporal.contract import TemporalContract, contract_from

SUPPORTED_FORMAT_VERSIONS = (1,)


@dataclass(frozen=True)
class Bundle:
    folder: Path
    network: str
    dataset: str
    input: dict
    preprocessing: dict
    postprocessing: dict
    outputs: dict
    precision: dict
    provenance: dict
    raw: dict
    temporal: TemporalContract = TemporalContract()

    def path(self, name: str) -> Path:
        return self.folder / name


def _schema():
    return json.loads(resources.files("radar_detector").joinpath("bundle_schema.json").read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_bundle(folder) -> Bundle:
    folder = Path(folder)
    manifest = folder / "bundle.json"
    try:
        data = json.loads(manifest.read_text())
    except FileNotFoundError:
        raise BundleError(f"{manifest} not found") from None
    except json.JSONDecodeError as e:
        raise BundleError(f"{manifest} is not valid JSON: {e}") from None

    version = data.get("bundle_format_version") if isinstance(data, dict) else None
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise BundleError(f"bundle format version {version} is not supported by this library "
                          f"(supported: {', '.join(map(str, SUPPORTED_FORMAT_VERSIONS))})")

    try:
        jsonschema.validate(data, _schema())
    except jsonschema.ValidationError as e:
        where = "/".join(map(str, e.absolute_path)) or "bundle.json"
        raise BundleError(f"{where}: {e.message}") from None

    for name, entry in data["files"].items():
        path = folder / name
        if not path.is_file():
            raise BundleError(f"{name} is listed in bundle.json but missing from {folder}")
        if _sha256(path) != entry["sha256"]:
            raise BundleError(f"{name} changed since export: its checksum does not match bundle.json")

    # A reduced-precision file made from an earlier model.onnx would pass its own checksum yet
    # run a different network than the bundle declares.
    source = data["files"]["model.onnx"]["sha256"]
    for precision, record in data["precision"]["artifacts"].items():
        if record["file"] not in data["files"]:
            raise BundleError(f"precision record {precision} names {record['file']}, which is not listed "
                              f"under files in bundle.json")
        if record["source_sha256"] != source:
            raise BundleError(f"the {precision} file {record['file']} was made from an earlier model.onnx; "
                              f"make it again with: python -m tools.make_precision_models {folder}")

    temporal = contract_from(data.get("temporal"))
    return Bundle(folder=folder, network=data["network"], dataset=data["dataset"],
                  input=data["input"], preprocessing=data["preprocessing"],
                  postprocessing=data["postprocessing"], outputs=data["outputs"],
                  precision=data["precision"], provenance=data["provenance"], raw=data, temporal=temporal)
