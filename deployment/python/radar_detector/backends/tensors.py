"""A tensor already on the GPU, which the backends take as input and can return as output, so
data that stays on the GPU between steps is not copied through the host."""
from dataclasses import dataclass

from radar_detector.errors import BackendError


@dataclass(frozen=True)
class DeviceTensor:
    """float32 memory on the backend's GPU, C-contiguous, owned by whoever allocated it.

    pointer: the CUDA device address. A backend reads it during run() only; its contents must
    be complete before run() is called."""
    pointer: int
    shape: tuple


def check_inputs(inputs: dict, names: list, shapes: dict) -> None:
    """One value per model input, no others; a DeviceTensor must have the input's exact shape,
    since a backend cannot tell how much memory sits behind its address."""
    if set(inputs) != set(names):
        raise BackendError(f"inputs {sorted(inputs)} do not match the model's inputs {names}")
    for name, value in inputs.items():
        if isinstance(value, DeviceTensor) and tuple(value.shape) != tuple(shapes[name]):
            raise BackendError(f"device input {name!r} has shape {tuple(value.shape)}, "
                               f"the model expects {tuple(shapes[name])}")
