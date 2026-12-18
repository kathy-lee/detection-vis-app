import numpy as np
import pytest

from radar_detector.backends.tensors import DeviceTensor
from radar_detector.temporal.window_store import HostStore, SingleStore
from tests.helpers import to_host

INPUT_SHAPE, AXIS = (1, 2, 4, 3, 3), 2   # window of 4 on axis 2, as T-RODNet's (1, 2, 16, 128, 128)
SLOT_SHAPE = (1, 2, 3, 3)


def slot(k):
    """Frame k: values distinct from every other frame's."""
    return (100.0 * k + np.arange(np.prod(SLOT_SHAPE), dtype=np.float32)).reshape(SLOT_SHAPE)


def window_of(*ks):
    return np.stack([slot(k) for k in ks], axis=AXIS)


def as_host(x):
    return to_host(x) if isinstance(x, DeviceTensor) else x


@pytest.fixture(params=["host", pytest.param("device", marks=pytest.mark.gpu)])
def store(request):
    if request.param == "host":
        yield HostStore(INPUT_SHAPE, AXIS)
        return
    from radar_detector.temporal.device_store import DeviceStore
    device = DeviceStore(INPUT_SHAPE, AXIS, 0)
    yield device
    device.close()


def test_slot_is_one_frame(store):
    assert store.slot.shape == SLOT_SHAPE and store.slot.dtype == np.float32


def test_order_after_wraparound(store):
    for k in range(6):
        store.push(slot(k))
    np.testing.assert_array_equal(as_host(store.input()), window_of(2, 3, 4, 5))


def test_missing_slots_repeat_the_first(store):
    store.push(slot(0))
    store.push(slot(1))
    np.testing.assert_array_equal(as_host(store.input()), window_of(0, 0, 0, 1))


def test_reset_forgets(store):
    for k in range(4):
        store.push(slot(k))
    store.reset()
    store.push(slot(9))
    np.testing.assert_array_equal(as_host(store.input()), window_of(9, 9, 9, 9))


def test_caller_may_reuse_the_slot(store):
    frame = slot(0)
    store.push(frame)
    frame[...] = -1.0
    store.push(slot(1))
    np.testing.assert_array_equal(as_host(store.input()), window_of(0, 0, 0, 1))


def test_writing_into_the_store_slot(store):
    # preprocessing may write straight into store.slot and push it
    for k in range(4):
        store.slot[...] = slot(k)
        store.push(store.slot)
    np.testing.assert_array_equal(as_host(store.input()), window_of(0, 1, 2, 3))


def test_single_store_hands_on_the_array():
    single = SingleStore((1, 2, 3, 3))
    frame = np.ones((1, 2, 3, 3), np.float32)
    single.push(frame)
    assert single.input() is frame
