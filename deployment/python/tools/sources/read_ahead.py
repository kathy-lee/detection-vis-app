"""Read the next frames from disk while the current one is processed, as a sensor delivers
frames independently of the processing.

- One background thread keeps up to depth frames read ahead and hands them over in order.
  Depth 0 reads in line, with wait_s = read_s.
- Each frame gets wait_s, the time the processing actually waited for it. read_s stays the
  real disk time.

    reader thread:  [read 1][read 2]   [read 3]   [read 4]
    processing:             |w|[detect 1]|w|[detect 2]|w|[detect 3]
                             wait_s: short, the read overlapped the previous detect

Without read-ahead each frame's read lies on the processing path in full:

    processing:     [read 1][detect 1][read 2][detect 2]"""
import queue
import threading
import time
from typing import Iterable, Iterator

_END = object()


class _Failed:
    def __init__(self, error: BaseException):
        self.error = error


def read_ahead(frames: Iterable, depth: int) -> Iterator:
    """Yield frames in order, keeping up to depth frames read ahead in one daemon thread.
    depth 0 reads in the caller's thread, with wait_s = read_s. An error in the source is raised
    here at that frame's position; closing the generator stops the thread within one frame."""
    if depth <= 0:
        for frame in frames:
            frame.wait_s = frame.read_s
            yield frame
        return

    buffer = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item):
        # a timeout, so a closed consumer is noticed while the buffer is full
        while not stop.is_set():
            try:
                buffer.put(item, timeout=0.05)
                return True
            except queue.Full:
                pass
        return False

    def reader():
        try:
            for frame in frames:
                if not put(frame):
                    return
            put(_END)
        except BaseException as e:  # handed to the consumer, raised there
            put(_Failed(e))

    thread = threading.Thread(target=reader, name="read-ahead", daemon=True)
    thread.start()
    try:
        while True:
            start = time.perf_counter()
            item = buffer.get()
            waited = time.perf_counter() - start
            if item is _END:
                return
            if isinstance(item, _Failed):
                raise item.error
            item.wait_s = waited
            yield item
    finally:
        stop.set()
        thread.join(timeout=1.0)
