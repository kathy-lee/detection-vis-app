"""Make a release: one folder holding the library wheel, the bundle as delivered, the benchmark
report that accepted it, the environment record and release notes.

    cd deployment/python && uv run python -m tools.release BUNDLE [--report PATH] [--out DIR]

Before anything is written, the release is refused when the report was measured on other model
files than the bundle holds, when no setting in it passes the accuracy tolerance, when the
library or equivalence tests fail, or when the wheel holds anything but radar_detector.

    <out>/radar_detector-<version>_<training run>_<date>/
        library/<wheel>
        library/constraints.txt   the exact package versions tested (uv pip install <wheel> -c constraints.txt)
        bundle/        bundle.json and the model files it lists (no engine cache: engines are
                       built for one GPU and TensorRT version, on the receiving machine)
        acceptance/    report.md, report.json
        environment.json
        RELEASE_NOTES.md
        release.json   what the next release compares against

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
DISTRIBUTION = "radar-detector"


def _key(row) -> str:
    return f"{row['backend']} {row['precision']}"


def check_report(bundle, report: dict) -> list[str]:
    """The reasons the report cannot accept this bundle; empty when it can."""
    problems = []
    recorded = report.get("bundle", {}).get("files") or {}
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
    if not any(row.get("result") == "PASS" for row in report.get("rows", [])):
        problems.append("no setting in the report has result PASS, so there is nothing to recommend")
    return problems


def recommended(report: dict) -> list[dict]:
    """The passing rows, fastest median total first."""
    passing = [row for row in report["rows"] if row.get("result") == "PASS"]
    return sorted(passing, key=lambda row: row["latency_ms"]["total"]["median"])


def release_record(library_version: str, bundle, report: dict, date: str) -> dict:
    return {"library_version": library_version, "date": date,
            "training_run": bundle.provenance["training_run"],
            "model_sha256": bundle.raw["files"]["model.onnx"]["sha256"],
            "recommended": {_key(row): row["latency_ms"]["total"]["median"] for row in recommended(report)}}


def _limit_line(row) -> str:
    if "error" in row:
        return f"- {_key(row)}: not measured ({row['error']})"
    metrics = row["accuracy"]["metrics"]
    deltas = ", ".join(f"{name} {m['delta']:.2f}" for name, m in metrics.items())
    tolerance = ", ".join(sorted({f"{m['max_drop']:.1f}" for m in metrics.values()}))
    return f"- {_key(row)}: {deltas} (tolerance {tolerance})"


def release_notes(library_version: str, bundle, report: dict, previous: dict | None) -> str:
    current = release_record(library_version, bundle, report, report.get("date", ""))
    run, epoch = bundle.provenance["training_run"], bundle.provenance["checkpoint"]["epoch"]
    lines = [f"# radar_detector {library_version} with {run}", "",
             "## Versions", "",
             f"- library: radar_detector {library_version} (the wheel in library/)",
             f"- bundle: format version {bundle.raw['bundle_format_version']}, training run `{run}`, epoch {epoch}",
             f"- model.onnx sha256: {current['model_sha256'][:12]}",
             f"- pairing: this library version runs this bundle; accepted by the benchmark of "
             f"{report.get('date', '?')} (acceptance/report.md)", "",
             "## Install", "",
             "To reproduce the acceptance numbers, install with the versions it was measured with:", "",
             "    uv pip install library/*.whl -c library/constraints.txt", "",
             "Without `-c`, any versions the library allows are installed. A different cuDNN, for example, "
             "changes ONNX Runtime FP16 latency and GPU memory, so benchmark again before relying on the numbers.", "",
             "## Recommended settings", "",
             "Only settings within the accuracy tolerance; fastest first.", "",
             "| backend | precision | median total ms | FPS | accuracy delta |",
             "|---|---|---|---|---|"]
    for row in recommended(report):
        deltas = ", ".join(f"{n} {m['delta']:+.2f}" for n, m in row["accuracy"]["metrics"].items())
        lines.append(f"| {row['backend']} | {row['precision']} | {row['latency_ms']['total']['median']:.1f} "
                     f"| {row['fps']:.1f} | {deltas} |")
    failing = [row for row in report["rows"] if row.get("result") != "PASS"]
    lines += ["", "## Known limits", ""]
    lines += [_limit_line(row) for row in failing] or ["- none: every measured setting passes"]
    lines += ["", "## Changes since the previous release", ""]
    if previous is None:
        lines.append("- first release")
    else:
        old_version = previous["library_version"]
        lines.append(f"- library: {old_version} → {library_version}" if old_version != library_version
                     else f"- library: unchanged ({library_version})")
        old_sha, new_sha = previous["model_sha256"], current["model_sha256"]
        lines.append(f"- model.onnx sha256: {old_sha[:12]} → {new_sha[:12]}" if old_sha != new_sha
                     else "- model: unchanged")
        old, new = previous["recommended"], current["recommended"]
        lines += [f"- added: {key}" for key in new if key not in old]
        lines += [f"- removed: {key}" for key in old if key not in new]
        lines += [f"- {key}: {old[key]:.1f} → {new[key]:.1f} ms median total" for key in new if key in old]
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


def previous_release(out_root: Path) -> dict | None:
    records = [json.loads(p.read_text()) for p in Path(out_root).glob("*/release.json")]
    return max(records, key=lambda r: r["date"]) if records else None


def make_release(bundle_dir, report_path, out_root, run_tests: bool = True) -> Path:
    from radar_detector.bundle import load_bundle
    # 1. the report must have measured exactly this bundle's model files, and something must pass
    bundle = load_bundle(bundle_dir)
    report_path, out_root = Path(report_path), Path(out_root)
    report = json.loads(report_path.read_text())
    report_md = report_path.with_name("report.md")
    problems = check_report(bundle, report)
    if not report_md.is_file():
        problems.append(f"{report_md} is missing")
    if problems:
        raise SystemExit("release refused:\n  " + "\n  ".join(problems))
    
    # 2. the regression check: the library suite, then the equivalence suite
    if run_tests and run_test_suites() != 0:
        raise SystemExit("release refused: the test suites failed")

    version = importlib.metadata.version(DISTRIBUTION)
    now = datetime.datetime.now()
    name = f"radar_detector-{version}_{bundle.provenance['training_run']}_{now:%Y-%m-%d_%H-%M-%S}"
    out_root.mkdir(parents=True, exist_ok=True)
    previous = previous_release(out_root)
    # everything goes into a temporary folder, renamed at the end, so a failure leaves no release
    tmp = out_root / f"{name}.tmp-{os.getpid()}"
    try:
        # 3. the wheel, refused if it holds anything but radar_detector
        (tmp / "library").mkdir(parents=True)
        with tempfile.TemporaryDirectory() as build_dir:
            wheel = build_wheel(Path(build_dir))
            stray = [f for f in wheel_files(wheel) if not f.startswith("radar_detector/") and ".dist-info/" not in f]
            if stray:
                raise SystemExit("release refused: the wheel holds files outside radar_detector: " + ", ".join(stray))
            shutil.copy2(wheel, tmp / "library" / wheel.name)
        (tmp / "library" / "constraints.txt").write_text("".join(f"{pin}\n" for pin in pinned_requirements()))

        # 4. the bundle as delivered (no engine cache), the acceptance report, the environment
        # record, the release notes and release.json, which the next release compares against
        (tmp / "bundle").mkdir()
        for file in ["bundle.json", *bundle.raw["files"]]:
            shutil.copy2(bundle.folder / file, tmp / "bundle" / file)
        (tmp / "acceptance").mkdir()
        shutil.copy2(report_path, tmp / "acceptance" / "report.json")
        shutil.copy2(report_md, tmp / "acceptance" / "report.md")
        (tmp / "environment.json").write_text(json.dumps(environment(), indent=2))
        (tmp / "RELEASE_NOTES.md").write_text(release_notes(version, bundle, report, previous))
        record = release_record(version, bundle, report, now.isoformat(timespec="seconds"))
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
    args = parser.parse_args()
    from tools.env import repo_env
    report = Path(args.report) if args.report else newest_report(args.bundle)
    out = Path(args.out) if args.out else Path(repo_env()["MODEL_ROOTDIR"]) / "releases"
    print(f"report: {report}")
    folder = make_release(args.bundle, report, out)
    print(f"release: {folder}")


if __name__ == "__main__":
    main()
