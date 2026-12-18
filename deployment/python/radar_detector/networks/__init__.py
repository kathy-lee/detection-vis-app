"""Per-network pre- and post-processing, one module per (network, dataset).

A module provides:
    validate(bundle)                       refuse a bundle it cannot use, before any session
    network_input_shape(preprocessing)     the tensor the network takes
    preprocess(frame, constants, out)      one frame -> its slot of the network input
                                           (the whole input for a single-frame model)
    postprocess(outputs, constants)        one frame's outputs -> (detections, maps, candidates)
    frame_outputs(outputs, position)       one window position's share of the outputs
    OUTPUT_KIND                            "maps": per-frame maps, combined before
                                           post-processing; "detections": post-processed per
                                           position, combined after
    WINDOW_AXIS                            the axis of the network input holding the frames of
                                           a window; None for a single-frame model
and, only if a bundle may combine detections with "nms":
    merge_detections(detections, constants)"""
from radar_detector.errors import BundleError


def module_for(network: str, dataset: str):
    if (network, dataset) == ("T_FFTRadNet", "RADIal"):
        from radar_detector.networks.t_fftradnet import radial
        return radial
    if (network, dataset) == ("T_RODNet", "CRUW"):
        from radar_detector.networks.t_rodnet import cruw
        return cruw
    raise BundleError(f"no processing module for network {network!r} on dataset {dataset!r}")
