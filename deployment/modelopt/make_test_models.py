"""Writes the library's small test models into deployment/python/tests/data/: the two-convolution
FP32 model (tiny_fp32.onnx) and its FP16 and INT8 versions made by modelopt_convert, so the
library tests can run the reduced-precision files without this environment.

    uv run python make_test_models.py"""
import tempfile
from pathlib import Path

from modelopt_convert import make_fp16, make_int8
from tiny_models import make_two_conv, write_calibration

DATA = Path(__file__).resolve().parents[1] / "python" / "tests" / "data"


def main():
    DATA.mkdir(exist_ok=True)
    fp32 = DATA / "tiny_fp32.onnx"
    make_two_conv(fp32)
    with tempfile.TemporaryDirectory() as tmp:
        calibration = Path(tmp) / "calibration.npz"
        write_calibration(calibration)
        make_fp16(str(fp32), str(calibration), str(DATA / "tiny_fp16.onnx"))
        make_int8(str(fp32), str(calibration), str(DATA / "tiny_int8.onnx"), [])
    print(f"written to {DATA}")


if __name__ == "__main__":
    main()
