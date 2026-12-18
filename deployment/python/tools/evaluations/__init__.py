"""How a bundle is evaluated on its dataset's test recordings, one module per (network, dataset).

A module provides:
    recordings(bundle_folder, limit)        [(name, frames)] in feeding order; limit: the first
                                            N frames over all recordings together
    score(bundle_folder, results, limit)    {name: [DetectionResult]} -> the reference metrics
    replay_frames(sequence)                 the frames of one recording, for replay"""

SUPPORTED = {("T_FFTRadNet", "RADIal"): "radial_evaluation", ("T_RODNet", "CRUW"): "cruw_evaluation"}


def evaluation_for(network: str, dataset: str):
    import importlib
    name = SUPPORTED.get((network, dataset))
    if name is None:
        known = ", ".join(f"{n} on {d}" for n, d in SUPPORTED)
        raise SystemExit(f"no evaluation for {network} on {dataset}; supported: {known}")
    return importlib.import_module(f"tools.evaluations.{name}")
