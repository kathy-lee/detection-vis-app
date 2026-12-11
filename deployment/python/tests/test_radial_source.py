import numpy as np
import pytest

from tools.sources.radial_source import RadialSource

HEADER = ("numSample,x1_pix,y1_pix,x2_pix,y2_pix,laser_X_m,laser_Y_m,laser_Z_m,radar_X_m,radar_Y_m,"
          "radar_R_m,radar_A_deg,radar_D_mps,radar_P_db,dataset,index,Difficult")


def row(sample, sequence, index):
    return f"{sample},0,0,0,0,0,0,0,0,0,10,0,0,0,{sequence},{index},0"


@pytest.fixture
def radial_root(tmp_path):
    rows = [row(7, "SEQ_B", 2), row(5, "SEQ_A", 1), row(5, "SEQ_A", 1),  # two objects in frame 5
            row(3, "SEQ_A", 0), row(9, "SEQ_A", 2), row(8, "SEQ_B", 1)]
    (tmp_path / "labels.csv").write_text("\n".join([HEADER] + rows) + "\n")
    (tmp_path / "radar_FFT").mkdir()
    for n in (3, 5, 7, 8, 9):
        np.save(tmp_path / "radar_FFT" / f"fft_{n:06d}.npy", np.full((2, 2, 1), n, np.complex64))
    return tmp_path


def test_sequences_listed(radial_root):
    assert RadialSource.sequences(radial_root) == ["SEQ_A", "SEQ_B"]


def test_sequence_order_follows_index_column(radial_root):
    assert [f.frame_id for f in RadialSource(radial_root, sequence="SEQ_A")] == [3, 5, 9]


def test_duplicate_label_rows_give_one_frame(radial_root):
    assert len(RadialSource(radial_root, sequence="SEQ_A")) == 3


def test_explicit_sample_ids_keep_their_order(radial_root):
    frames = list(RadialSource(radial_root, sample_ids=[9, 3]))
    assert [f.frame_id for f in frames] == [9, 3] and frames[0].data[0, 0, 0] == 9


def test_read_time_recorded(radial_root):
    frame = next(iter(RadialSource(radial_root, sequence="SEQ_B")))
    assert frame.frame_id == 8 and frame.read_s > 0 and frame.data.dtype == np.complex64


def test_unknown_sequence_refused(radial_root):
    with pytest.raises(ValueError, match="SEQ_Z"):
        RadialSource(radial_root, sequence="SEQ_Z")
