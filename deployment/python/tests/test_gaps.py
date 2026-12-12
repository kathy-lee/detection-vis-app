from radar_detector.temporal.gaps import GapDetector


def gaps(detector, frames):
    return [detector.is_gap(seq, t) for seq, t in frames]


def test_seq_decides():
    assert gaps(GapDetector(None), [(1, None), (2, None), (4, None), (4, None), (5, None)]) == \
        [False, False, True, True, False]
    # consecutive seq wins over a timestamp jump
    assert gaps(GapDetector(0.1), [(1, 0.0), (2, 5.0)]) == [False, False]


def test_timestamps():
    assert gaps(GapDetector(0.1), [(None, 0.0), (None, 0.14), (None, 0.30)]) == [False, False, True]


def test_timestamps_used_when_only_one_frame_has_seq():
    assert gaps(GapDetector(0.1), [(None, 0.0), (7, 0.5)]) == [False, True]


def test_backwards_timestamp_is_a_gap():
    assert gaps(GapDetector(0.1), [(None, 1.0), (None, 0.9)]) == [False, True]


def test_no_information_no_gap():
    assert gaps(GapDetector(None), [(None, None), (None, None)]) == [False, False]
    assert gaps(GapDetector(None), [(None, 0.0), (None, 9.0)]) == [False, False]


def test_first_frame_after_reset_is_never_a_gap():
    detector = GapDetector(None)
    gaps(detector, [(1, None)])
    detector.reset()
    assert detector.is_gap(9, None) is False


def test_break_stream():
    detector = GapDetector(None)
    gaps(detector, [(1, None)])
    detector.break_stream()
    assert gaps(detector, [(2, None), (3, None)]) == [True, False]
