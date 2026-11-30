"""Per-network pre- and post-processing, one module per (network, dataset)."""
from radar_detector.errors import BundleError


def module_for(network: str, dataset: str):
    if (network, dataset) == ("T_FFTRadNet", "RADIal"):
        from radar_detector.networks.t_fftradnet import radial
        return radial
    raise BundleError(f"no processing module for network {network!r} on dataset {dataset!r}")
