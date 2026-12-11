"""T-RODNet on CRUW -> ONNX: 16 consecutive frames in, one confidence map per class and frame out.

Runs in the repository's .venv (it needs the backend and PyTorch):

    .venv/bin/python deployment/python/tools/export_t_rodnet_cruw.py RUN_NAME --onnx-only model.onnx"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parents[1]))

from tools.env import repo_env  # noqa: E402

logger = logging.getLogger("export")

RUN = "T_RODNet_CRUW_Oct-21-2026_10:04:46"
# (batch, real and imaginary part, frames, range, azimuth)
NETWORK_INPUT_SHAPE = (1, 2, 16, 128, 128)


def build_network(model_config, checkpoint):
    import torch
    from detection_vis_backend.networks.network import T_RODNet

    net = T_RODNet(**{k: v for k, v in model_config.items() if k != "class"})
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["net_state_dict"]
    net.load_state_dict(state)
    return net.eval(), state


def export_onnx(net, path: Path, opset: int = 17) -> None:
    """The raw confidence maps are exported as they are: the network was trained with mean squared
    error on them, so no sigmoid belongs after it."""
    import onnx
    import torch

    x = torch.zeros(NETWORK_INPUT_SHAPE)
    with torch.no_grad():
        output_shape = net.eval()(x).shape
        torch.onnx.export(net, x, str(path), opset_version=opset,
                          input_names=["input"], output_names=["confmaps"], do_constant_folding=True)
    # The exporter cannot infer the output's size and leaves most of it open; the backends
    # allocate their output buffers from the size in the file.
    model = onnx.load(str(path))
    for dim, size in zip(model.graph.output[0].type.tensor_type.shape.dim, output_shape, strict=True):
        dim.dim_value = size
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="training run folder name under MODEL_ROOTDIR")
    parser.add_argument("--epoch", type=int, help="checkpoint epoch (default: the last)")
    parser.add_argument("--onnx-only", type=Path, required=True, metavar="PATH", help="write only the ONNX model, to PATH")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    env = repo_env()
    for key in ("DATASET_ROOTDIR", "MODEL_ROOTDIR"):
        os.environ.setdefault(key, env[key])
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:postgres@localhost/postgres")
    from detection_vis_backend.train.inference_cost import find_checkpoint

    run_dir = Path(env["MODEL_ROOTDIR"]) / args.run
    info = json.loads((run_dir / "train_info.txt").read_text())
    checkpoint = find_checkpoint(str(run_dir), args.epoch)
    net, _ = build_network(info["model_config"], checkpoint)
    args.onnx_only.parent.mkdir(parents=True, exist_ok=True)
    logger.info("exporting %s to %s", Path(checkpoint).name, args.onnx_only)
    export_onnx(net, args.onnx_only)
    print(f"model: {args.onnx_only}")


if __name__ == "__main__":
    main()
