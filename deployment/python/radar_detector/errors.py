"""Error types a caller can tell apart: a bad bundle, a bad input frame, a backend failure."""


class RadarDetectorError(Exception):
    """Base of every error the library raises on purpose."""


class BundleError(RadarDetectorError):
    """The bundle cannot be used: unknown format version, schema violation, changed files."""


class InputError(RadarDetectorError):
    """A frame does not match the bundle's input declaration or holds NaN / infinity."""


class BackendError(RadarDetectorError):
    """The inference backend cannot run as asked (unknown backend or precision, no GPU)."""


class EngineError(RadarDetectorError):
    """A TensorRT engine is missing, stale or failed to build."""
