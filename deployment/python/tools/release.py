"""Make a release: one folder holding the library wheel, the bundle as delivered, the benchmark
report that accepted it, the environment record and release notes.

    cd deployment/python && uv run python -m tools.release BUNDLE [--report PATH] [--out DIR]

Before anything is written, the release is refused when the report was measured on other model
files than the bundle holds, when no setting in it passes the accuracy tolerance, when the
library or equivalence tests fail, or when the wheel holds anything but radar_detector.

    <out>/radar_detector-<version>_<bundle folder name>_<date>/
        library/<wheel>
        library/constraints.txt   the exact package versions tested (uv pip install <wheel> -c constraints.txt)
        bundle/        bundle.json and the model files it lists (no engine cache: engines are
                       built for one GPU and TensorRT version, on the receiving machine)
        acceptance/    report.md, report.json
        environment.json
        RELEASE_NOTES.md
        release.json   what the next release compares against

With --library cpp the folder releases the C++ library instead: no wheel, no test suites of the
Python library. It is refused when the report lacks a measured C++ row for a TensorRT precision
of the bundle (benchmark with --cpp-build), when no C++ row passes the accuracy tolerance, when
the C++ source has uncommitted changes, or when the source as packed does not configure, build
and pass its unit tests.

    <out>/radar_detector_cpp-<version>_<bundle folder name>_<date>/
        library/cpp/   the C++ source as committed, with bundle_schema.json and, under
                       tests/data/models, the small models its GPU tests read
        bundle/  acceptance/  RELEASE_NOTES.md  release.json   as above

--report defaults to the newest report under <bundle>_evaluation/benchmark/, --out to
MODEL_ROOTDIR/releases."""
import argparse
import datetime
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_DIR.parents[1]
CPP_DIR = PYTHON_DIR.parent / "cpp"
DISTRIBUTION = "radar-detector"


def _library(row) -> str:
    """Which library a row measured. Reports from before the C++ library have no such field;
    they measured the Python library."""
    return row.get("library", "python")


def rows_of(report: dict, library: str) -> list[dict]:
    return [row for row in report.get("rows", []) if _library(row) == library]


def _key(row) -> str:
    return f"{row['backend']} {row['precision']}" + (" (C++)" if _library(row) == "cpp" else "")


def _missing_cpp_rows(bundle, report: dict) -> list[str]:
    """A C++ release needs a measured C++ row for every TensorRT precision the bundle has."""
    problems = []
    measured = {row["precision"]: row for row in rows_of(report, "cpp") if row["backend"] == "tensorrt"}
    for precision in ["fp32", *bundle.precision["artifacts"]]:
        again = "benchmark this bundle again with --cpp-build"
        if precision not in measured:
            problems.append(f"the report has no C++ row for tensorrt {precision}; {again}")
        elif "error" in measured[precision]:
            problems.append(f"the C++ row for tensorrt {precision} was not measured "
                            f"({measured[precision]['error']}); {again}")
    return problems


def check_report(bundle, report: dict, library: str = "python") -> list[str]:
    """The reasons the report cannot accept this bundle for a release of the given library;
    empty when it can. Only that library's rows are judged."""
    problems = []
    header = report.get("bundle", {})
    # Earlier window benchmarks recorded the setting only at the top level.
    temporal = header.get("temporal", report.get("temporal"))
    if temporal != bundle.raw.get("temporal") or report.get("temporal", temporal) != temporal:
        problems.append("the report's temporal setting does not match the bundle")
    recorded = header.get("files") or {}
    for name, entry in bundle.raw["files"].items():
        if name not in recorded:
            problems.append(f"{name} is not recorded in the report; benchmark this bundle again")
        elif recorded[name].get("sha256") != entry["sha256"]:
            problems.append(f"{name} has changed since the report was measured "
                            f"(report {recorded[name].get('sha256', '?')[:12]}, bundle {entry['sha256'][:12]}); "
                            "benchmark this bundle again")
    if report.get("limit"):
        problems.append(f"the report scored only the first {report['limit']} test frames (--limit), so its "
                        "accuracy is not comparable with the reference; benchmark without --limit")
    if library == "cpp":
        problems += _missing_cpp_rows(bundle, report)
    if not any(row.get("result") == "PASS" for row in rows_of(report, library)):
        which = "C++ setting" if library == "cpp" else "setting"
        problems.append(f"no {which} in the report has result PASS, so there is nothing to recommend")
    return problems


def recommended(report: dict, library: str = "python") -> list[dict]:
    """The library's passing rows, fastest median total first."""
    passing = [row for row in rows_of(report, library) if row.get("result") == "PASS"]
    return sorted(passing, key=lambda row: row["latency_ms"]["total"]["median"])


def baseline_version(report: dict) -> str | None:
    """The version of the Python library measured in the same benchmark session."""
    return next((row["library_version"] for row in rows_of(report, "python") if row.get("library_version")), None)


def release_record(library_version: str, bundle, report: dict, date: str, library: str = "python",
                   build: dict | None = None) -> dict:
    """build: for a C++ release, the commit and the versions its source was built with."""
    record = {"library_version": library_version, "date": date,
              "bundle": bundle.folder.name, "temporal": bundle.raw.get("temporal"),
              "training_run": bundle.provenance["training_run"],
              "model_sha256": bundle.raw["files"]["model.onnx"]["sha256"],
              "recommended": {_key(row): row["latency_ms"]["total"]["median"]
                              for row in recommended(report, library)}}
    if library == "cpp":
        record = {"library": "cpp", **record, "baseline": {"library": "python", "version": baseline_version(report)},
                  **(build or {})}
    return record


def _limit_line(row) -> str:
    if "error" in row:
        return f"- {_key(row)}: not measured ({row['error']})"
    metrics = row["accuracy"]["metrics"]
    deltas = ", ".join(f"{name} {m['delta']:.2f}" for name, m in metrics.items())
    tolerance = ", ".join(sorted({f"{m['max_drop']:.1f}" for m in metrics.values()}))
    return f"- {_key(row)}: {deltas} (tolerance {tolerance})"


def _not_below_python(report: dict) -> list[str]:
    """The recommended C++ settings whose time inside the library is not below that of the same
    Python setting, by the median or by the 99th percentile."""
    python = {(row["backend"], row["precision"]): row["library_ms"]
              for row in rows_of(report, "python") if row.get("library_ms")}
    lines = []
    for row in recommended(report, "cpp"):
        ours, theirs = row.get("library_ms"), python.get((row["backend"], row["precision"]))
        if ours and theirs and (ours["median"] >= theirs["median"] or ours["p99"] >= theirs["p99"]):
            lines.append(f"- {_key(row)}: not below the Python library (library median {ours['median']:.1f} "
                         f"against {theirs['median']:.1f} ms, p99 {ours['p99']:.1f} against {theirs['p99']:.1f} ms)")
    return lines


def _speed_limits(report: dict, library: str = "python") -> list[str]:
    """The recommended settings that do not simply meet the deadline."""
    rate = report["rate_hz"]
    deadline = f"{1000 / rate:.1f} ms"
    lines = []
    for row in recommended(report, library):
        verdict = row.get("meets_deadline")  # absent in older reports
        if verdict == "no":
            lines.append(f"- {_key(row)}: cannot keep up with {rate:g} Hz, {row['library_mean_ms']:.1f} ms "
                         f"per frame on average against {deadline}")
        elif verdict == "with buffering":
            lines.append(f"- {_key(row)}: some frames miss the {deadline} deadline (p99 "
                         f"{row['library_ms']['p99']:.1f} ms); live use needs a buffer for waiting frames")
    return lines


def _coverage_notes(contract) -> list[str]:
    lines = []
    if contract.fill == "none" and contract.window > 1:
        lines.append(f"Recordings shorter than {contract.window} frames produce no results.")
        first = min(contract.covers)
        if first == 1:
            lines.append("The first frame of each recording gets no result.")
        elif first:
            lines.append(f"The first {first} frames of each recording get no result.")
    elif contract.fill == "repeat_first":
        lines.append("The first window is padded with copies of the first frame.")
    tail = contract.window - 1 - max(contract.covers)
    if tail == 1:
        lines.append("The last frame of each recording gets no result.")
    elif tail:
        lines.append(f"The last {tail} frames of each recording get no result.")
    if contract.stride > 1:
        extra = "additional " if tail else ""
        unit = "frame" if contract.stride == 2 else "frames"
        lines.append(f"Depending on the recording length, the window schedule can leave up to "
                     f"{contract.stride - 1} {extra}{unit} at the end without a result.")
    if contract.covers != tuple(range(contract.window)):
        lines.append("Only the listed window positions can produce results. Positions are numbered from zero.")
    return lines


def _bundle_notes(bundle, report: dict) -> list[str]:
    from tools.benchmark import temporal_line

    lines = []
    if "temporal" in bundle.raw:
        lines += ["## Window and frame coverage", "",
                  temporal_line(bundle.raw["temporal"], report.get("window_store")), "",
                  *_coverage_notes(bundle.temporal), "",
                  "Call `flush()` at the end of each recording to collect pending results.", ""]
    published = bundle.provenance.get("published_accuracy")
    if published:
        metrics = ", ".join(f"{key} {value:.2f}" for key, value in published["metrics"].items())
        status = "reproduced" if published["reproduced"] else "not reproduced"
        lines += ["## Published accuracy", "",
                  f"{published['source']} reports {metrics}. The reproduction status ({status}) "
                  "applies to the published setting.", ""]
        reference = bundle.provenance.get("reference_accuracy")
        if reference:
            scores = ", ".join(f"{key} {value:.2f}" for key, value in reference["metrics"].items())
            lines += [f"The reference for this bundle is {scores}. Accuracy deltas below use this reference.", ""]
    return lines


def _version_lines(library_version: str, report: dict, library: str, build: dict | None) -> list[str]:
    if library == "python":
        return [f"- library: radar_detector {library_version} (the wheel in library/)"]
    lines = [f"- library: radar_detector (C++) {library_version} (the source in library/cpp/)"]
    if build:
        lines.append(f"- built and tested with: TensorRT {build['tensorrt']}, CUDA runtime {build['cuda_runtime']}, "
                     f"compiler {build['compiler']}, CMake {build['cmake']}")
    baseline = baseline_version(report)
    if baseline:
        lines.append(f"- baseline: Python library {baseline}, measured in the same benchmark session; its rows "
                     "stand beside the C++ rows in acceptance/report.md")
    return lines


def _install_lines(library: str) -> list[str]:
    if library == "python":
        return ["To reproduce the acceptance numbers, install with the versions it was measured with:", "",
                "    uv pip install library/*.whl -c library/constraints.txt", "",
                "Without `-c`, any versions the library allows are installed. A different cuDNN, for example, "
                "changes ONNX Runtime FP16 latency and GPU memory, so benchmark again before relying on the numbers."]
    return ["The library is delivered as source. Build and install it from `library/cpp/` with CMake; "
            "`library/cpp/README.md` says what is needed and gives the commands. TensorRT engines are built on the "
            "receiving machine, at the first use of a precision or beforehand with `cpp_build_engine`."]


def release_notes(library_version: str, bundle, report: dict, previous: dict | None, library: str = "python",
                  build: dict | None = None) -> str:
    current = release_record(library_version, bundle, report, report.get("date", ""), library)
    run, epoch = bundle.provenance["training_run"], bundle.provenance["checkpoint"]["epoch"]
    title = "radar_detector (C++)" if library == "cpp" else "radar_detector"
    lines = [f"# {title} {library_version} with {bundle.folder.name}", "",
             "## Versions", "",
             *_version_lines(library_version, report, library, build),
             f"- bundle: format version {bundle.raw['bundle_format_version']}, training run `{run}`, epoch {epoch}",
             f"- model.onnx sha256: {current['model_sha256'][:12]}",
             f"- pairing: this library version runs this bundle; accepted by the benchmark of "
             f"{report.get('date', '?')} (acceptance/report.md)", "",
             *_bundle_notes(bundle, report),
             "## Install", "",
             *_install_lines(library), "",
             "## Recommended settings", "",
             "Only settings within the accuracy tolerance; fastest first. The deadline is "
             f"{1000 / report['rate_hz']:.1f} ms, one frame at {report['rate_hz']:g} Hz, measured on the "
             "benchmark's PC.", "",
             "| backend | precision | median total ms | FPS | library p99 ms | meets deadline | accuracy delta |",
             "|---|---|---|---|---|---|---|"]
    for row in recommended(report, library):
        deltas = ", ".join(f"{n} {m['delta']:+.2f}" for n, m in row["accuracy"]["metrics"].items())
        p99 = f"{row['library_ms']['p99']:.1f}" if "library_ms" in row else "—"
        lines.append(f"| {row['backend']} | {row['precision']} | {row['latency_ms']['total']['median']:.1f} "
                     f"| {row['fps']:.1f} | {p99} | {row.get('meets_deadline', '—')} | {deltas} |")
    failing = [row for row in rows_of(report, library) if row.get("result") != "PASS"]
    slower = _not_below_python(report) if library == "cpp" else []
    lines += ["", "## Known limits", ""]
    lines += ([_limit_line(row) for row in failing] + _speed_limits(report, library) + slower
              or ["- none found in the benchmark"])
    lines += ["", "## Changes since the previous release", ""]
    if previous is None:
        lines.append("- first C++ release" if library == "cpp" else "- first release")
    else:
        old_version = previous["library_version"]
        if library == "python" and old_version.startswith("0.1.") and not library_version.startswith("0.1."):
            lines.append("- detect() now returns a list. Iterate over it even for single-frame models.")
        lines.append(f"- library: {old_version} → {library_version}" if old_version != library_version
                     else f"- library: unchanged ({library_version})")
        old_sha, new_sha = previous["model_sha256"], current["model_sha256"]
        lines.append(f"- model.onnx sha256: {old_sha[:12]} → {new_sha[:12]}" if old_sha != new_sha
                     else "- model: unchanged")
        old, new = previous["recommended"], current["recommended"]
        lines += [f"- added: {key}" for key in new if key not in old]
        lines += [f"- removed: {key}" for key in old if key not in new]
        lines += [f"- {key}: {old[key]:.1f} → {new[key]:.1f} ms median total" for key in new if key in old]
        if (library == "python" and "temporal" in bundle.raw and old_version == "0.2.0"
                and library_version != old_version):
            lines.append("- median total now counts only the frames on which the network runs; 0.2.0 counted "
                         "every input frame. A higher value here means the measurement changed, not the speed.")
    return "\n".join(lines) + "\n"


def wheel_files(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as z:
        return z.namelist()


def build_wheel(out_dir: Path) -> Path:
    """Source archive first, then the wheel from it: a wheel built straight from the folder would
    also take whatever a stale build/ directory still holds."""
    subprocess.run(["uv", "build", "--out-dir", str(out_dir)], cwd=PYTHON_DIR, check=True)
    (wheel,) = Path(out_dir).glob("*.whl")
    return wheel


def run_test_suites() -> int:
    """The library suite, then the equivalence suite in the app's .venv; the first non-zero exit."""
    library = subprocess.run(["uv", "run", "pytest", "tests", "--ignore=tests/equivalence", "-q"], cwd=PYTHON_DIR)
    if library.returncode:
        return library.returncode
    env = {**os.environ, "PYTHONPATH": str(PYTHON_DIR)}
    equivalence = subprocess.run([str(REPO_ROOT / ".venv" / "bin" / "python"), "-m", "pytest",
                                  str(PYTHON_DIR / "tests" / "equivalence"), "-q"], cwd=REPO_ROOT, env=env)
    return equivalence.returncode


def environment() -> dict:
    """The benchmark's environment record plus the versions of the library's dependencies."""
    from tools.benchmark import environment as benchmark_environment
    packages = {}
    for requirement in importlib.metadata.requires(DISTRIBUTION) or []:
        name = re.split(r"[\s\[<>=!~;]", requirement, maxsplit=1)[0]
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {**benchmark_environment(), "packages": packages}


def pinned_requirements(root: str = DISTRIBUTION) -> list[str]:
    """name==version for every installed package the library needs, followed through extras such as
    onnxruntime-gpu[cuda,cudnn], so an install can reproduce the tested versions exactly. The
    library's own requirements stay loose; a newer cuDNN, for example, changes ONNX Runtime FP16
    latency and memory."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    pins, seen, todo = {}, set(), [(root, frozenset())]
    while todo:
        name, extras = todo.pop()
        if (canonicalize_name(name), extras) in seen:
            continue
        seen.add((canonicalize_name(name), extras))
        dist = importlib.metadata.distribution(name)
        pins[canonicalize_name(dist.metadata["Name"])] = dist.version
        for text in dist.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not any(requirement.marker.evaluate({"extra": extra})
                                              for extra in (extras or {""})):
                continue
            todo.append((requirement.name, frozenset(requirement.extras)))
    del pins[canonicalize_name(root)]
    return [f"{name}=={version}" for name, version in sorted(pins.items())]


def cpp_version(cpp_dir: Path = CPP_DIR) -> str:
    """The C++ library's version, as its CMake project states it."""
    text = (Path(cpp_dir) / "CMakeLists.txt").read_text()
    return re.search(r"project\(\s*radar_detector\s+VERSION\s+([\d.]+)", text).group(1)


def cpp_source(deployment_dir: Path = PYTHON_DIR.parent) -> tuple[str, dict[str, Path]]:
    """The commit and the files of a C++ release's library/cpp/ folder, each with the file it is
    copied from: what git tracks of the C++ folder, the bundle schema, and the small models of
    the Python tests, which the C++ tests on the GPU read. Refused while any of them has
    uncommitted changes, so that the release can be traced to the commit."""
    deployment_dir = Path(deployment_dir)
    paths = ["cpp", "bundle_schema.json", "python/tests/data/tiny_*.onnx"]

    def git(*arguments) -> str:
        return subprocess.run(["git", "-C", str(deployment_dir), *arguments, "--", *paths],
                              check=True, capture_output=True, text=True).stdout

    changed = git("status", "--porcelain", "--untracked-files=no").rstrip()
    if changed:
        raise SystemExit("release refused: commit these changes to the C++ source first:\n" + changed)
    files = {}
    for name in git("ls-files").splitlines():
        if name.startswith("cpp/"):
            target = name.removeprefix("cpp/")
        elif name.startswith("python/"):
            target = f"tests/data/models/{Path(name).name}"
        else:
            target = name
        files[target] = deployment_dir / name
    commit = subprocess.run(["git", "-C", str(deployment_dir), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    return commit, files


def sdk_folders() -> tuple[Path, Path]:
    """The TensorRT and CUDA runtime folders the packed C++ source is built against."""
    from tools.env import repo_env
    root = Path(repo_env()["DETECTION_SDK_ROOTDIR"])
    return root / "tensorrt", root / "cuda"


def sdk_versions(tensorrt_dir: Path, cuda_dir: Path) -> dict:
    header = (Path(tensorrt_dir) / "include" / "NvInferVersion.h").read_text()
    parts = [re.search(rf"#define\s+(?:NV_TENSORRT_{part}|TRT_{part}_ENTERPRISE)\s+(\d+)", header).group(1)
             for part in ("MAJOR", "MINOR", "PATCH", "BUILD")]
    runtime = (Path(cuda_dir) / "lib" / "libcudart.so").resolve().name
    return {"tensorrt": ".".join(parts), "cuda_runtime": runtime.removeprefix("libcudart.so.")}


def run_command(command: list[str], cwd: Path) -> tuple[int, str]:
    """The exit code and everything the command printed."""
    done = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return done.returncode, done.stdout


def check_packed_source(source: Path, run_command=run_command) -> dict:
    """Configure, build and unit-test the C++ source as it was copied into the release, in a
    build folder of its own: proof that the copy is complete and compiles. Returns the versions
    it was built with; a failing step refuses the release with the end of that step's output."""
    tensorrt_dir, cuda_dir = sdk_folders()
    with tempfile.TemporaryDirectory() as build:
        steps = [("configure", ["cmake", "-S", str(source), "-B", build, "-G", "Ninja",
                                f"-DTENSORRT_ROOT={tensorrt_dir}", f"-DCUDA_ROOT={cuda_dir}"]),
                 ("build", ["cmake", "--build", build]),
                 ("unit tests", ["ctest", "--test-dir", build, "-L", "unit", "--output-on-failure"])]
        outputs = {}
        for step, command in steps:
            print(f"packed C++ source: {step} ...", flush=True)
            code, outputs[step] = run_command(command, source)
            if code == 0 and step == "unit tests" and "No tests were found" in outputs[step]:
                code = 1
            if code:
                raise SystemExit(f"release refused: the packed C++ source failed at \"{step}\" "
                                 f"({' '.join(command)}):\n" + "\n".join(outputs[step].splitlines()[-30:]))
    compiler = re.search(r"The CXX compiler identification is (.+)", outputs["configure"])
    cmake = re.search(r"cmake version (\S+)", run_command(["cmake", "--version"], source)[1])
    return {**sdk_versions(tensorrt_dir, cuda_dir), "compiler": compiler.group(1).strip() if compiler else None,
            "cmake": cmake.group(1) if cmake else None}


def previous_release_folder(out_root: Path, bundle, library: str = "python") -> tuple[dict, Path] | None:
    """The record and the folder of the newest earlier release of the same library and bundle.
    Records without a library are Python releases; legacy records identify single-frame bundles
    by training run alone."""
    found = []
    for path in Path(out_root).glob("*/release.json"):
        record = json.loads(path.read_text())
        if record.get("library", "python") != library:
            continue
        if "bundle" in record:
            matches = record["bundle"] == bundle.folder.name
        else:
            matches = "temporal" not in bundle.raw and record.get("training_run") == bundle.provenance["training_run"]
        if matches:
            found.append((record, path.parent))
    return max(found, key=lambda entry: entry[0]["date"]) if found else None


def previous_release(out_root: Path, bundle, library: str = "python") -> dict | None:
    """The record of the newest earlier release of the same library and bundle."""
    found = previous_release_folder(out_root, bundle, library)
    return found[0] if found else None


def source_differences(released: Path, files: dict[str, Path]) -> list[str]:
    """The files that differ between the C++ source packed in an earlier release and the source
    about to be packed: changed, added or removed."""
    released = Path(released)
    earlier = {str(p.relative_to(released)) for p in released.rglob("*") if p.is_file()}
    return sorted(name for name in earlier | set(files)
                  if name not in earlier or name not in files
                  or (released / name).read_bytes() != files[name].read_bytes())


def _same_file(released: Path, current: Path) -> bool:
    return released.is_file() and released.read_bytes() == Path(current).read_bytes()


def _pack_wheel(library_dir: Path) -> None:
    """The wheel, refused if it holds anything but radar_detector, and the tested versions."""
    with tempfile.TemporaryDirectory() as build_dir:
        wheel = build_wheel(Path(build_dir))
        stray = [f for f in wheel_files(wheel) if not f.startswith("radar_detector/") and ".dist-info/" not in f]
        if stray:
            raise SystemExit("release refused: the wheel holds files outside radar_detector: " + ", ".join(stray))
        shutil.copy2(wheel, library_dir / wheel.name)
    (library_dir / "constraints.txt").write_text("".join(f"{pin}\n" for pin in pinned_requirements()))


def _pack_cpp_source(files: dict[str, Path], target: Path) -> None:
    for name, source in files.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / name)


def make_release(bundle_dir, report_path, out_root, run_tests: bool = True, library: str = "python",
                 run_command=run_command) -> Path:
    """library: "python" packs the wheel, "cpp" the C++ source. run_command runs the commands that
    build and test the packed C++ source."""
    from radar_detector.bundle import load_bundle
    # 1. the report must have measured exactly this bundle's model files, and something must pass
    bundle = load_bundle(bundle_dir)
    report_path, out_root = Path(report_path), Path(out_root)
    report = json.loads(report_path.read_text())
    report_md = report_path.with_name("report.md")
    problems = check_report(bundle, report, library)
    if not report_md.is_file():
        problems.append(f"{report_md} is missing")
    if problems:
        raise SystemExit("release refused:\n  " + "\n  ".join(problems))

    # 2. the regression check. Python: the library suite, then the equivalence suite. C++: the
    # packed source is built and tested further down, once it is copied.
    cpp = library == "cpp"
    if cpp:
        version = cpp_version()
        # The report must describe the library that is packed, not an earlier one.
        measured = sorted({str(row.get("library_version")) for row in rows_of(report, "cpp")} - {version})
        if measured:
            raise SystemExit(f"release refused: the report measured C++ library {', '.join(measured)}, this "
                             f"release packs {version}; benchmark this bundle again with --cpp-build")
        commit, source_files = cpp_source()
    else:
        if run_tests and run_test_suites() != 0:
            raise SystemExit("release refused: the test suites failed")
        version = importlib.metadata.version(DISTRIBUTION)

    now = datetime.datetime.now()
    prefix = "radar_detector_cpp" if cpp else "radar_detector"
    name = f"{prefix}-{version}_{bundle.folder.name}_{now:%Y-%m-%d_%H-%M-%S}"
    out_root.mkdir(parents=True, exist_ok=True)
    previous, previous_folder = previous_release_folder(out_root, bundle, library) or (None, None)
    if cpp and previous and previous["library_version"] == version:
        # One version number names one source: two releases of it must pack the same files.
        differing = source_differences(previous_folder / "library" / "cpp", source_files)
        if differing:
            raise SystemExit(f"release refused: release {previous_folder.name} has the same version {version} "
                             "but other source:\n  " + "\n  ".join(differing) + "\nGive the changed library a new "
                             "version number, or delete that release if it was never delivered.")
        # A second release needs a reason: a bundle or a report the previous one does not hold.
        if (_same_file(previous_folder / "bundle" / "bundle.json", bundle.folder / "bundle.json")
                and _same_file(previous_folder / "acceptance" / "report.json", report_path)):
            raise SystemExit(f"release refused: nothing changed since release {previous_folder.name}: same "
                             f"version {version}, same source, same bundle, same report")
    # everything goes into a temporary folder, renamed at the end, so a failure leaves no release
    tmp = out_root / f"{name}.tmp-{os.getpid()}"
    try:
        # 3. the library: the wheel, or the C++ source, which must build and pass its unit tests
        # from where it was copied
        (tmp / "library").mkdir(parents=True)
        build = None
        if cpp:
            _pack_cpp_source(source_files, tmp / "library" / "cpp")
            build = {"source_commit": commit, **check_packed_source(tmp / "library" / "cpp", run_command)}
        else:
            _pack_wheel(tmp / "library")

        # 4. the bundle as delivered (no engine cache), the acceptance report, the environment
        # record of the Python packages, the release notes and release.json, which the next
        # release compares against
        (tmp / "bundle").mkdir()
        for file in ["bundle.json", *bundle.raw["files"]]:
            shutil.copy2(bundle.folder / file, tmp / "bundle" / file)
        (tmp / "acceptance").mkdir()
        shutil.copy2(report_path, tmp / "acceptance" / "report.json")
        shutil.copy2(report_md, tmp / "acceptance" / "report.md")
        if not cpp:
            (tmp / "environment.json").write_text(json.dumps(environment(), indent=2))
        (tmp / "RELEASE_NOTES.md").write_text(release_notes(version, bundle, report, previous, library, build))
        record = release_record(version, bundle, report, now.isoformat(timespec="seconds"), library, build)
        (tmp / "release.json").write_text(json.dumps(record, indent=2))
        final = out_root / name
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def newest_report(bundle_dir) -> Path:
    from tools.evaluations.paths import benchmark_dir
    reports = sorted(benchmark_dir(bundle_dir).glob("*/report.json"), key=lambda p: p.parent.name)
    if not reports:
        raise SystemExit(f"no benchmark report under {benchmark_dir(bundle_dir)}; run tools.benchmark first")
    return reports[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="bundle folder")
    parser.add_argument("--report", help="benchmark report.json (default: the newest for this bundle)")
    parser.add_argument("--out", help="releases folder (default: MODEL_ROOTDIR/releases)")
    parser.add_argument("--library", choices=["python", "cpp"], default="python",
                        help="which library to release with the bundle (default: python)")
    args = parser.parse_args()
    from tools.env import repo_env
    report = Path(args.report) if args.report else newest_report(args.bundle)
    out = Path(args.out) if args.out else Path(repo_env()["MODEL_ROOTDIR"]) / "releases"
    print(f"report: {report}")
    folder = make_release(args.bundle, report, out, library=args.library)
    print(f"release: {folder}")


if __name__ == "__main__":
    main()
