"""Comparing two benchmark reports of one bundle: what changed in the environment, the accuracy and the speed."""
import json

import pytest

from tools.compare_reports import (accuracy_cell, bundle_differences, environment_changes, load_report, main,
                                   matched_rows, render, run_differences, speed_cell)


def row(library="python", precision="fp32", ap=90.0, median=10.0, p99=11.0, load=1.0, version="0.2.2",
        result="PASS", misses=0.0):
    return {"library": library, "library_version": version, "backend": "tensorrt", "precision": precision,
            "library_ms": {"median": median, "p99": p99}, "load_s": load, "deadline_miss_rate": misses,
            "result": result, "accuracy": {"metrics": {"AP": {"value": ap}}}}


def report(rows, environment=None, date="2026-12-21_22-27-30", **settings):
    base = {"bundle": {"files": {"model.onnx": {"sha256": "a"}}}, "rate_hz": 5, "limit": None, "read_ahead": 2,
            "temporal": None, "window_store": None, "max_drop": {"AP": 1.0},
            "environment": environment or {"gpu": "GPU, 580.1", "os": "Linux-7.2"}, "date": date, "rows": rows}
    return base | settings


def test_changed_environment_entry_is_named_with_both_values():
    old = report([], {"gpu": "GPU, 580.1", "os": "Linux-7.2"})
    new = report([], {"gpu": "GPU, 580.2", "os": "Linux-7.2"})
    assert environment_changes(old, new) == ["gpu: GPU, 580.1 → GPU, 580.2"]


def test_same_environment_gives_no_lines():
    assert environment_changes(report([]), report([])) == []


def test_environment_entry_in_only_one_report_is_named():
    old = report([], {"gpu": "GPU, 580.1"})
    new = report([], {"gpu": "GPU, 580.1", "cudnn": "9.28"})
    assert environment_changes(old, new) == ["cudnn: (not recorded) → 9.28"]


def test_same_run_settings_give_no_lines():
    assert run_differences(report([]), report([])) == []


def test_changed_run_setting_is_named_with_both_values():
    assert run_differences(report([]), report([], limit=100)) == ["limit: None → 100"]


def bundle(**fields):
    return {"network": "T_FFTRadNet", "training_run": "run_a", "epoch": 131,
            "files": {"model.onnx": {"sha256": "a"}, "model_fp16.onnx": {"sha256": "b"}}} | fields


def test_same_bundle_gives_no_lines():
    assert bundle_differences(report([], bundle=bundle()), report([], bundle=bundle())) == []


def test_entry_an_early_report_lacks_and_a_later_one_has_empty_is_no_difference():
    """Reports from before the window models have no "temporal" entry; later ones have it as null."""
    old, new = report([], bundle=bundle()), report([], bundle=bundle(temporal=None))
    assert bundle_differences(old, new) == []
    del old["temporal"], old["window_store"]
    assert run_differences(old, new) == []


def test_window_setting_an_early_report_keeps_beside_the_bundle_is_no_difference():
    """The first benchmarks of window models wrote "temporal" only beside the bundle's record."""
    window = {"window": 16, "stride": 1}
    old = report([], bundle=bundle(), temporal=window)
    new = report([], bundle=bundle(temporal=window), temporal=window)
    assert bundle_differences(old, new) == []


def test_model_file_with_other_content_is_named():
    new = report([], bundle=bundle(files={"model.onnx": {"sha256": "a"}, "model_fp16.onnx": {"sha256": "c"}}))
    assert bundle_differences(report([], bundle=bundle()), new) == ["model_fp16.onnx: other content"]


def test_model_file_in_only_one_report_is_named():
    new = report([], bundle=bundle(files={"model.onnx": {"sha256": "a"}}))
    assert bundle_differences(report([], bundle=bundle()), new) == ["model_fp16.onnx: only in the old report"]
    assert bundle_differences(new, report([], bundle=bundle())) == ["model_fp16.onnx: only in the new report"]


def test_changed_entry_of_the_bundle_is_named_with_both_values():
    new = report([], bundle=bundle(training_run="run_b", temporal={"window": 16}))
    assert bundle_differences(report([], bundle=bundle()), new) == ["training_run: run_a → run_b",
                                                                    "temporal: None → {'window': 16}"]


def test_other_bundle_is_no_difference_of_the_run_settings():
    new = report([], bundle=bundle(training_run="run_b"))
    assert run_differences(report([], bundle=bundle()), new) == []


def test_text_says_that_the_differences_include_the_effect_of_another_bundle():
    new = report([], bundle=bundle(files={"model.onnx": {"sha256": "z"}, "model_fp16.onnx": {"sha256": "b"}}))
    text = render(report([], bundle=bundle()), new)
    assert "The two runs measured different bundles; the differences below include their effect:" in text
    assert "  model.onnx: other content" in text
    assert "not comparable" not in text


def test_equal_accuracy_is_shown_once():
    assert accuracy_cell(90.469, 90.469) == "90.47"


def test_changed_accuracy_shows_both_values_and_the_difference():
    assert accuracy_cell(90.47, 90.12) == "90.47 → 90.12 (-0.35)"
    assert accuracy_cell(75.9, 76.21) == "75.90 → 76.21 (+0.31)"


def test_speed_shows_both_values_and_the_change_in_percent():
    assert speed_cell(10.0, 10.5) == "10.00 → 10.50 (+5.0 %)"
    assert speed_cell(10.0, 9.0) == "10.00 → 9.00 (-10.0 %)"


def test_speed_from_zero_has_no_percent():
    assert speed_cell(0.0, 0.1) == "0.00 → 0.10"


def test_rows_are_matched_by_library_backend_and_precision_in_the_order_of_the_new_report():
    old = report([row("python", "fp32", median=1.0), row("cpp", "fp32", median=2.0),
                  row("python", "fp16", median=3.0)])
    new = report([row("python", "fp16", median=30.0), row("cpp", "fp32", median=20.0),
                  row("python", "fp32", median=10.0)])
    pairs, only_old, only_new = matched_rows(old, new)
    medians = [(a["library_ms"]["median"], b["library_ms"]["median"]) for a, b in pairs]
    assert medians == [(3.0, 30.0), (2.0, 20.0), (1.0, 10.0)]
    assert (only_old, only_new) == ([], [])


def test_settings_in_only_one_report_are_listed():
    old = report([row("python", "fp32"), row("cpp", "int8")])
    new = report([row("python", "fp32"), row("cpp", "fp16")])
    pairs, only_old, only_new = matched_rows(old, new)
    assert len(pairs) == 1
    assert (only_old, only_new) == (["cpp tensorrt int8"], ["cpp tensorrt fp16"])


def test_row_without_a_library_field_is_a_row_of_the_python_library():
    early = row("python", "fp32")
    del early["library"]
    pairs, only_old, only_new = matched_rows(report([early]), report([row("python", "fp32")]))
    assert len(pairs) == 1 and (only_old, only_new) == ([], [])


def test_text_names_dates_environment_and_one_line_per_setting():
    old = report([row("cpp", "fp32", ap=90.0, median=10.0, p99=11.0, load=1.0, version="0.1.0")],
                 {"gpu": "GPU, 580.1"})
    new = report([row("cpp", "fp32", ap=90.0, median=9.0, p99=11.0, load=1.2, version="0.1.0")],
                 {"gpu": "GPU, 580.2"}, date="2026-12-29_10-00-00")
    text = render(old, new)
    assert "old: 2026-12-21_22-27-30" in text and "new: 2026-12-29_10-00-00" in text
    assert "gpu: GPU, 580.1 → GPU, 580.2" in text
    assert "| cpp 0.1.0 | tensorrt | fp32 | 90.00 | PASS |" in text
    assert ("| cpp 0.1.0 | tensorrt | fp32 | 10.00 → 9.00 (-10.0 %) | 11.00 → 11.00 (+0.0 %) | "
            "1.00 → 1.20 (+20.0 %) | 0.0 → 0.0 |") in text


def test_text_begins_with_a_line_that_says_what_follows():
    assert render(report([]), report([])).splitlines()[:2] == ["==== Comparison of two benchmark reports ====", ""]


def test_text_names_the_bundle_of_a_report_that_records_it():
    text = render(report([]), report([], date="2026-12-29_10-00-00", bundle_name="T_RODNet_CRUW_run_stream"))
    assert "old: 2026-12-21_22-27-30\n" in text
    assert "new: 2026-12-29_10-00-00, bundle T_RODNet_CRUW_run_stream\n" in text


def test_bundle_name_is_not_a_run_setting():
    assert run_differences(report([]), report([], bundle_name="T_RODNet_CRUW_run_stream")) == []


def test_text_says_when_nothing_changed_in_the_environment():
    assert "Environment: unchanged" in render(report([]), report([]))


def test_text_shows_a_changed_library_version_and_result():
    old = report([row("cpp", version="0.1.0", result="PASS", misses=0.0)])
    new = report([row("cpp", version="0.1.1", result="FAIL", misses=0.042)])
    text = render(old, new)
    assert "| cpp 0.1.0 → 0.1.1 | tensorrt | fp32 | 90.00 | PASS → FAIL |" in text
    assert "| 0.0 → 4.2 |" in text


def test_text_warns_when_the_two_runs_are_not_comparable():
    text = render(report([]), report([], limit=100))
    assert "The two runs differ in their settings, so their numbers are not comparable:" in text
    assert "limit: None → 100" in text


def test_text_lists_settings_measured_in_only_one_report():
    text = render(report([row("cpp", "int8")]), report([row("cpp", "fp16")]))
    assert "Only in the old report: cpp tensorrt int8" in text
    assert "Only in the new report: cpp tensorrt fp16" in text


def test_value_an_early_report_does_not_have_is_shown_as_a_dash():
    early = row("python", "fp32", load=1.0)
    del early["library_ms"], early["result"]
    text = render(report([early]), report([row("python", "fp32", median=10.0, p99=11.0, load=1.2)]))
    assert "| python 0.2.2 | tensorrt | fp32 | 90.00 | - → PASS |" in text
    assert "| python 0.2.2 | tensorrt | fp32 | - → 10.00 | - → 11.00 | 1.00 → 1.20 (+20.0 %) | 0.0 → 0.0 |" in text


def test_report_is_loaded_from_its_file_or_its_folder(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps(report([])))
    assert load_report(tmp_path) == load_report(tmp_path / "report.json") == report([])


def test_missing_report_is_refused_by_name(tmp_path):
    with pytest.raises(SystemExit, match="no report.json"):
        load_report(tmp_path / "nowhere")


def test_command_prints_the_comparison(tmp_path, capsys):
    for name, date in (("old", "2026-12-21_22-27-30"), ("new", "2026-12-29_10-00-00")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps(report([row()], date=date)))
    main([str(tmp_path / "old"), str(tmp_path / "new")])
    printed = capsys.readouterr().out
    assert "new: 2026-12-29_10-00-00" in printed and "| python 0.2.2 | tensorrt | fp32 |" in printed
