"""Two benchmark reports of one bundle -> what changed from the older to the newer one.

    uv run python -m tools.compare_reports OLD NEW

OLD and NEW are report folders of tools.benchmark, <bundle>_evaluation/benchmark/<date>, or the
report.json in them. Printed: the entries of the environment that differ (GPU and driver,
operating system, TensorRT and so on), and for every setting both reports measured, the accuracy
and the speed in the old and the new run. Rows of the Python and of the C++ library are compared
each with its own.

The tool reads the two files and runs nothing. It does not judge the differences: two runs on the
same PC differ a little by themselves, so an unexpected difference in speed calls for a second
run. Two things are said before the tables, when they apply: that the two runs were made with
other settings (--limit, the sensor rate and so on), as their numbers are then not comparable; and
that they measured different bundles, by the bundle's record and the checksums of its model files,
as the differences then include the effect of the other model."""
import argparse
import json
from pathlib import Path

RUN_SETTINGS = ("rate_hz", "limit", "read_ahead", "window_store", "max_drop")
NOT_RECORDED = "(not recorded)"
MISSING = "-"


def load_report(path) -> dict:
    """path: a report.json or the folder that holds it."""
    path = Path(path)
    file = path / "report.json" if path.is_dir() else path
    if not file.is_file():
        raise SystemExit(f"no report.json at {path}")
    return json.loads(file.read_text())


def environment_changes(old: dict, new: dict) -> list[str]:
    before, after = old.get("environment", {}), new.get("environment", {})
    return [f"{key}: {before.get(key, NOT_RECORDED)} → {after.get(key, NOT_RECORDED)}"
            for key in dict.fromkeys([*before, *after]) if before.get(key) != after.get(key)]


def run_differences(old: dict, new: dict) -> list[str]:
    """The settings of the two runs that differ; with any of them the numbers are not comparable.
    An entry a report does not have counts as empty: early reports lack the later entries."""
    return [f"{key}: {old.get(key)} → {new.get(key)}" for key in RUN_SETTINGS if old.get(key) != new.get(key)]


def _bundle_record(report: dict) -> dict:
    record = dict(report.get("bundle", {}))
    # The first benchmarks of window models wrote the window setting only beside the record.
    record.setdefault("temporal", report.get("temporal"))
    return record


def bundle_differences(old: dict, new: dict) -> list[str]:
    """What differs between the bundles the two runs measured: the entries of the bundle's record,
    then its model files by their checksums. An entry a report does not have counts as empty."""
    before, after = _bundle_record(old), _bundle_record(new)
    lines = [f"{key}: {before.get(key)} → {after.get(key)}" for key in dict.fromkeys([*before, *after])
             if key != "files" and before.get(key) != after.get(key)]
    files_before, files_after = before.get("files", {}), after.get("files", {})
    for name in dict.fromkeys([*files_before, *files_after]):
        if name not in files_after:
            lines.append(f"{name}: only in the old report")
        elif name not in files_before:
            lines.append(f"{name}: only in the new report")
        elif files_before[name] != files_after[name]:
            lines.append(f"{name}: other content")
    return lines


def _setting(row: dict) -> tuple[str, str, str]:
    # Reports from before the C++ library have no such field; they measured the Python library.
    return row.get("library", "python"), row["backend"], row["precision"]


def matched_rows(old: dict, new: dict) -> tuple[list[tuple[dict, dict]], list[str], list[str]]:
    """The rows both reports have, as (old row, new row) in the order of the new report, and the
    settings only the old and only the new report measured."""
    before = {_setting(row): row for row in old.get("rows", [])}
    after = {_setting(row): row for row in new.get("rows", [])}
    pairs = [(before[setting], row) for setting, row in after.items() if setting in before]
    return (pairs, [" ".join(setting) for setting in before if setting not in after],
            [" ".join(setting) for setting in after if setting not in before])


def accuracy_cell(old: float, new: float) -> str:
    return f"{old:.2f}" if old == new else f"{old:.2f} → {new:.2f} ({new - old:+.2f})"


def speed_cell(old: float | None, new: float | None) -> str:
    """None stands for a value the report does not have; early reports lack some."""
    if old is None or new is None:
        return " → ".join(MISSING if value is None else f"{value:.2f}" for value in (old, new))
    return f"{old:.2f} → {new:.2f}" + (f" ({(new - old) / old * 100:+.1f} %)" if old else "")


def _value(row: dict, *keys):
    for key in keys:
        if not isinstance(row, dict) or key not in row:
            return None
        row = row[key]
    return row


def _changed(old, new) -> str:
    return f"{old}" if old == new else f"{old} → {new}"


def _head(old_row: dict, new_row: dict) -> str:
    library, backend, precision = _setting(new_row)
    versions = _changed(old_row.get("library_version", "?"), new_row.get("library_version", "?"))
    return f"| {library} {versions} | {backend} | {precision} |"


def _table(header: list[str], lines: list[str]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *lines]


def _named(report: dict) -> str:
    """The report's date, and the bundle's folder name where the report records it."""
    name = report.get("bundle_name")
    return f"{report.get('date')}, bundle {name}" if name else str(report.get("date"))


def render(old: dict, new: dict) -> str:
    lines = ["==== Comparison of two benchmark reports ====", "", f"old: {_named(old)}", f"new: {_named(new)}", ""]

    differing = run_differences(old, new)
    if differing:
        lines += ["The two runs differ in their settings, so their numbers are not comparable:",
                  *(f"  {line}" for line in differing), ""]

    other_bundle = bundle_differences(old, new)
    if other_bundle:
        lines += ["The two runs measured different bundles; the differences below include their effect:",
                  *(f"  {line}" for line in other_bundle), ""]

    changes = environment_changes(old, new)
    lines += ["Environment:", *(f"  {line}" for line in changes), ""] if changes else ["Environment: unchanged", ""]

    pairs, only_old, only_new = matched_rows(old, new)
    lines += [f"Only in the old report: {setting}" for setting in only_old]
    lines += [f"Only in the new report: {setting}" for setting in only_new]
    if not pairs:
        return "\n".join(lines).rstrip() + "\n"
    if only_old or only_new:
        lines.append("")

    metrics = list(dict.fromkeys(name for _, row in pairs for name in row["accuracy"]["metrics"]))
    accuracy = []
    for before, after in pairs:
        was, now = before["accuracy"]["metrics"], after["accuracy"]["metrics"]
        cells = [accuracy_cell(was[name]["value"], now[name]["value"]) if name in was and name in now else "-"
                 for name in metrics]
        accuracy.append(" ".join([_head(before, after), *(f"{cell} |" for cell in cells),
                                  f"{_changed(before.get('result', MISSING), after.get('result', MISSING))} |"]))
    lines += ["Accuracy", *_table(["library", "backend", "precision", *metrics, "result"], accuracy), ""]

    speed = []
    for before, after in pairs:
        misses = " → ".join(MISSING if rate is None else f"{rate * 100:.1f}"
                            for rate in (_value(before, "deadline_miss_rate"), _value(after, "deadline_miss_rate")))
        cells = [speed_cell(_value(before, "library_ms", "median"), _value(after, "library_ms", "median")),
                 speed_cell(_value(before, "library_ms", "p99"), _value(after, "library_ms", "p99")),
                 speed_cell(_value(before, "load_s"), _value(after, "load_s")), misses]
        speed.append(" ".join([_head(before, after), *(f"{cell} |" for cell in cells)]))
    lines += ["Speed, old → new", *_table(["library", "backend", "precision", "library median ms", "library p99 ms",
                                           "load s", "missed deadlines %"], speed)]
    return "\n".join(lines) + "\n"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="the older report: its folder or its report.json")
    parser.add_argument("new", help="the newer report: its folder or its report.json")
    args = parser.parse_args(arguments)
    print(render(load_report(args.old), load_report(args.new)), end="")


if __name__ == "__main__":
    main()
