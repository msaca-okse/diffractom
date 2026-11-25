"""Experiment configuration (cfg) shared by the operators."""

# Every cfg key an operator reads (operators, differentiable/). A keyword argument of an operator that is neither a
# named parameter nor one of these is a typo: it raises instead of being kept unused in cfg.
CFG_KEYS = frozenset({
    "Nx", "Ny", "My", "N_Omega", "N_eta", "angle_range", "eta_angle_range", "energy", "cor_offset", "voxel_size",
    "k_direction_0", "p_direction_0", "detector_direction_origin", "detector_direction_positive_90",
    "N_Omega_subdivisions", "N_eta_subdivisions", "peak_width",
})


def merge_cfg(cfg, kwargs, owner):
    """cfg with the keyword overrides (e.g. N_Omega=50 overrides cfg['N_Omega']); unknown keywords raise TypeError."""
    unknown = sorted(set(kwargs) - CFG_KEYS)
    if unknown:
        raise TypeError(f"{owner}: unknown argument(s) {', '.join(map(repr, unknown))} (neither a parameter nor a "
                        f"cfg key: {', '.join(sorted(CFG_KEYS))})")
    return {**cfg, **kwargs}
