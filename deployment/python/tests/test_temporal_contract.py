import pytest

from radar_detector.bundle import load_bundle
from radar_detector.errors import BundleError
from radar_detector.temporal.contract import TemporalContract, check_output_kind, contract_from
from tests.test_bundle import make_bundle

EVAL = {"window": 16, "stride": 8, "covers": "all", "combine": "mean", "fill": "none", "frame_period_s": 1 / 30}
STREAM = {"window": 16, "stride": 1, "covers": [15], "fill": "none"}


def test_absent_is_single_frame():
    assert contract_from(None) == TemporalContract()


def test_bundle_without_block_is_single_frame(tmp_path):
    assert load_bundle(make_bundle(tmp_path)).temporal == TemporalContract()


@pytest.mark.parametrize("block", [EVAL, STREAM])
def test_both_settings_load(tmp_path, block):
    temporal = load_bundle(make_bundle(tmp_path, temporal=block)).temporal
    assert temporal.window == 16


def test_all_expands_to_every_index():
    assert contract_from(EVAL).covers == tuple(range(16))


def test_covers_list_is_sorted():
    block = {**EVAL, "stride": 16, "covers": [15, 3]}
    del block["combine"]
    assert contract_from(block).covers == (3, 15)


@pytest.mark.parametrize("block, frames, ends", [
    (EVAL, 40, [15, 23, 31, 39]),                                                    # waits for a full window
    ({"window": 4, "stride": 2, "covers": [3], "fill": "repeat_first"}, 7, [0, 2, 4, 6]),   # padded from the start
    ({"window": 1, "stride": 1, "covers": [0], "fill": "none"}, 3, [0, 1, 2])])      # single frame: every frame
def test_calls_end_on_these_frames(block, frames, ends):
    contract = contract_from(block)
    assert [i for i in range(frames) if contract.call_ends_on(i)] == ends
    assert contract.first_end == ends[0]


@pytest.mark.parametrize("change, message", [
    ({"stride": 17}, "stride"), ({"covers": [16]}, "covers"),
    ({"combine": None}, "combine"),                              # overlap without combine (key removed)
    ({"stride": 16}, "combine"),                                 # combine without overlap
    ({"stride": 1, "covers": [15]}, "combine"),
    ({"state": {}}, "state"), ({"window": 0}, "window"), ({"frame_period_s": 0}, "frame_period_s"),
    ({"covers": []}, "covers"), ({"covers": [3, 3]}, "covers"), ({"combine": "median"}, "combine"),
    ({"fill": "zeros"}, "fill")])
def test_bad_blocks_refused(tmp_path, change, message):
    block = {**EVAL, **change}
    for key in [k for k, v in change.items() if v is None]:
        del block[key]
    with pytest.raises(BundleError, match=message):
        load_bundle(make_bundle(tmp_path, temporal=block))


@pytest.mark.parametrize("combine, kind, ok", [
    ("mean", "maps", True), ("max", "detections", False), ("nms", "detections", True), ("nms", "maps", False),
    ("latest", "maps", True), ("latest", "detections", True), (None, "maps", True)])
def test_combine_fits_output_kind(combine, kind, ok):
    contract = TemporalContract(window=16, stride=8, covers=tuple(range(16)), combine=combine)
    if ok:
        check_output_kind(contract, kind)
    else:
        with pytest.raises(BundleError, match=combine):
            check_output_kind(contract, kind)


@pytest.mark.parametrize("metrics", [{"AP": 81.18, "AR": 85.99}])
def test_published_accuracy_loads(tmp_path, metrics):
    from tests.test_bundle import minimal_bundle_json
    provenance = minimal_bundle_json("0")["provenance"]
    provenance["published_accuracy"] = {"metrics": metrics, "source": "paper, table 3", "reproduced": True}
    assert load_bundle(make_bundle(tmp_path, provenance=provenance)).provenance["published_accuracy"]["reproduced"]


def test_published_accuracy_needs_source(tmp_path):
    from tests.test_bundle import minimal_bundle_json
    provenance = minimal_bundle_json("0")["provenance"]
    provenance["published_accuracy"] = {"metrics": {"AP": 81.18}, "reproduced": True}
    with pytest.raises(BundleError, match="source"):
        load_bundle(make_bundle(tmp_path, provenance=provenance))
