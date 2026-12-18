"""The T-FFTRadNet / RADIal input layout and normalisation as PyTorch layers, so the exported
graph does what radar_detector.networks.t_fftradnet.radial.preprocess otherwise does in NumPy."""
import torch


class InputTransform(torch.nn.Module):
    """layout=True: takes the stored frame as float32 (N, 512 range, 256 Doppler, 16 receivers,
    2 = real, imaginary) and lays it out as (N, 32, 512, 256), real parts in channels 0-15 and
    imaginary parts in 16-31. layout=False: takes (N, 32, 512, 256) as it is. Either way each
    channel then becomes (x - mean) / std."""

    def __init__(self, mean, std, layout: bool):
        super().__init__()
        self.layout = layout
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).reshape(1, 32, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).reshape(1, 32, 1, 1))

    def forward(self, x):
        if self.layout:
            n, r, d, rx, _ = x.shape
            x = x.permute(0, 4, 3, 1, 2).reshape(n, 2 * rx, r, d)
        return (x - self.mean) / self.std


def with_input_transform(net: torch.nn.Module, statistics: dict, layout: bool) -> torch.nn.Module:
    """net preceded by InputTransform built from statistics["input_mean"] and ["input_std"]."""
    return torch.nn.Sequential(InputTransform(statistics["input_mean"], statistics["input_std"], layout), net)
