"""The window store in GPU memory: each frame is copied to the GPU once, and the window is
assembled there, so the backend reads it without a copy from the host.

Memory, allocated once: one page-locked host slot, a ring of `window` slots on the GPU and
one GPU input buffer. The window axis is not the first (T-RODNet: axis 2 of
(1, 2, 16, 128, 128)), so in the input a frame is `height` separate stretches of `width`
bytes, `window * width` apart; one 2D copy per frame puts it there."""
import math

import numpy as np
from cuda.bindings import runtime as cudart

from radar_detector.backends.tensors import DeviceTensor
from radar_detector.errors import BackendError
from radar_detector.temporal.window_store import slot_shape, window_order

FLOAT32_BYTES = 4


def _check(result, what):
    err, *values = result if isinstance(result, tuple) else (result,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise BackendError(f"CUDA {what} failed: {err}")
    return values[0] if len(values) == 1 else values


class DeviceStore:
    def __init__(self, input_shape: tuple, window_axis: int, device_id: int = 0):
        self.input_shape, self.window = tuple(input_shape), input_shape[window_axis]
        self._height = math.prod(input_shape[:window_axis])
        self._width = math.prod(input_shape[window_axis + 1:]) * FLOAT32_BYTES
        self._slot_bytes = self._height * self._width
        self._ring = self._input = self._stream = None
        _check(cudart.cudaSetDevice(device_id), "set device")
        # numpy owns the slot memory and CUDA only pins it, as in TensorRTBackend
        self.slot = np.empty(slot_shape(input_shape, window_axis), np.float32)
        _check(cudart.cudaHostRegister(self.slot.ctypes.data, self.slot.nbytes, cudart.cudaHostRegisterDefault),
               "page-locking")
        self._registered = True
        self._ring = _check(cudart.cudaMalloc(self.window * self._slot_bytes), "device allocation")
        self._input = _check(cudart.cudaMalloc(self.window * self._slot_bytes), "device allocation")
        self._stream = _check(cudart.cudaStreamCreate(), "stream create")
        self._count = 0

    def push(self, slot: np.ndarray) -> None:
        """Copies the frame to its ring slot on the GPU; returns when the copy is done, so the
        caller may reuse its array at once."""
        if slot is not self.slot:
            np.copyto(self.slot, slot)
        target = self._ring + (self._count % self.window) * self._slot_bytes
        _check(cudart.cudaMemcpyAsync(target, self.slot.ctypes.data, self._slot_bytes,
                                      cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream), "copy")
        _check(cudart.cudaStreamSynchronize(self._stream), "stream synchronize")
        self._count += 1

    def input(self) -> DeviceTensor:
        """The window on the GPU, oldest frame first; overwritten by the next call."""
        if self._count == 0:
            raise RuntimeError("no frame pushed since the last reset")
        for i, k in enumerate(window_order(self._count, self.window)):
            _check(cudart.cudaMemcpy2DAsync(
                self._input + i * self._width, self.window * self._width,
                self._ring + k * self._slot_bytes, self._width, self._width, self._height,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, self._stream), "copy")
        _check(cudart.cudaStreamSynchronize(self._stream), "stream synchronize")
        return DeviceTensor(self._input, self.input_shape)

    def reset(self) -> None:
        self._count = 0

    def close(self) -> None:
        for pointer in (self._ring, self._input):
            if pointer is not None:
                cudart.cudaFree(pointer)
        if getattr(self, "_registered", False):
            cudart.cudaHostUnregister(self.slot.ctypes.data)
            self._registered = False
        if self._stream is not None:
            cudart.cudaStreamDestroy(self._stream)
        self._ring = self._input = self._stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown may have unloaded the CUDA bindings
            pass
